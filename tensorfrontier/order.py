"""Work orders that split the axes to eliminate between two independent ends.

An order is the only document shared with the ends.  For every sample it
declares the inputs (name, version, geometry), the requested output-axis
order, and a decomposition of the eliminated axes into non-overlapping
segments.  A sample states which decomposition it uses:

``box``
    The eliminated axes form a domain indexed by their cross product.  Each
    segment fixes one or more index values for every eliminated axis, so it
    names a nonempty sub-box; the boxes tile the domain.  Every input is
    contracted inside every box, so each end needs every input of the sample
    (the order grants them as shared inputs), and a segment reading is the
    exact contraction of the box.  The sample reading is the exact sum of the
    segment readings.  This is the layout in which partial sums may cancel
    against each other or leave the ordinary float range while the batch
    reading stays representable.

``split``
    Each segment owns a disjoint group of the inputs and contracts them over
    its own eliminated axes; no other segment can reach those axes.  A segment
    reading is the exact contraction of its group, and the sample reading is
    the elementwise exact product of the segment readings.  This is the layout
    in which an end receives only the inputs of its own segment.

Readings come back on the sorted surviving axes declared below, and the
receiver permutes the combined reading into the requested output order.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod


LAYOUTS = ("box", "split")


@dataclass(frozen=True)
class Source:
    """The geometry and version of one input, without its numerical payload."""

    name: str
    version: str
    axes: tuple
    shape: tuple

    def __post_init__(self):
        axes, shape = tuple(self.axes), tuple(int(s) for s in self.shape)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("input names must be nonempty strings")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("input versions must be nonempty strings")
        if len(axes) != len(shape) or any(
            not isinstance(a, str) or not a for a in axes
        ):
            raise ValueError("source axes must be labels matching the shape")
        if len(set(axes)) != len(axes) or any(s < 1 for s in shape):
            raise ValueError("source axes must be unique with positive extents")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "shape", shape)

    def encode(self):
        return {
            "name": self.name,
            "version": self.version,
            "axes": list(self.axes),
            "shape": list(self.shape),
        }

    @classmethod
    def decode(cls, payload):
        return cls(
            payload["name"],
            payload["version"],
            tuple(payload["axes"]),
            tuple(payload["shape"]),
        )


@dataclass(frozen=True)
class Segment:
    """A non-overlapping piece of the elimination domain."""

    id: str
    slices: tuple  # ((axis, (index, ...)), ...) sorted by axis
    terms: tuple   # inputs contracted in this segment

    def __post_init__(self):
        object.__setattr__(
            self, "slices", tuple(sorted((a, tuple(sorted(s))) for a, s in self.slices))
        )
        object.__setattr__(self, "terms", tuple(self.terms))
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("segment ids must be nonempty strings")
        axes = [axis for axis, _ in self.slices]
        if not axes:
            raise ValueError("segments must slice at least one eliminated axis")
        if len(set(axes)) != len(axes):
            raise ValueError("segment slices must name distinct axes")
        for axis, keys in self.slices:
            if not isinstance(axis, str) or not axis:
                raise ValueError("segment axes must be nonempty labels")
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("segment slices must select distinct indices")
            if any(type(key) is not int or key < 0 for key in keys):
                raise ValueError("segment indices must be nonnegative integers")
        if not self.terms or len(set(self.terms)) != len(self.terms):
            raise ValueError("segment terms must be distinct and nonempty")
        if any(not isinstance(term, str) or not term for term in self.terms):
            raise ValueError("segment terms must be input names")

    def axes(self):
        return tuple(axis for axis, _ in self.slices)

    def selection(self):
        return dict(self.slices)

    def encode(self):
        return {
            "id": self.id,
            "slices": [[axis, list(keys)] for axis, keys in self.slices],
            "terms": list(self.terms),
        }

    @classmethod
    def decode(cls, payload):
        return cls(
            payload["id"],
            tuple((axis, tuple(keys)) for axis, keys in payload["slices"]),
            tuple(payload["terms"]),
        )


def grid(sequences):
    if not sequences:
        return [()]
    head, *tail = sequences
    rest = grid(tail)
    return [(item,) + suffix for item in head for suffix in rest]


@dataclass(frozen=True)
class Sample:
    id: str
    output: tuple
    sources: tuple
    layout: str
    segments: tuple

    def __post_init__(self):
        object.__setattr__(self, "output", tuple(self.output))
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "segments", tuple(self.segments))
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("sample ids must be nonempty strings")
        if self.layout not in LAYOUTS:
            raise ValueError(f"unknown segment layout {self.layout!r}")
        if len(set(self.output)) != len(self.output):
            raise ValueError("output axes must be distinct")
        names = [source.name for source in self.sources]
        if not names or len(set(names)) != len(names):
            raise ValueError("sample input names must be distinct and nonempty")
        if not self.segments:
            raise ValueError("samples must have at least one segment")
        if len({segment.id for segment in self.segments}) != len(self.segments):
            raise ValueError("segment ids must be unique within a sample")
        self._validate()

    # -- geometry -----------------------------------------------------
    def match(self):
        return {source.name: source for source in self.sources}

    def sizes(self):
        table = {}
        for source in self.sources:
            for axis, extent in zip(source.axes, source.shape):
                table[axis] = extent
        return table

    def hidden(self):
        sizes = self.sizes()
        keep = set(self.output)
        return tuple(axis for axis in sizes if axis not in keep)

    def out_shape(self):
        sizes = self.sizes()
        return tuple(sizes[axis] for axis in self.output)

    def out_slots(self):
        return prod(self.out_shape())

    def surviving(self):
        return tuple(sorted(self.output))

    def shared_names(self):
        hidden = set(self.hidden())
        return tuple(
            source.name
            for source in self.sources
            if not any(axis in hidden for axis in source.axes)
        )

    def segment(self, segment_id):
        for segment in self.segments:
            if segment.id == segment_id:
                return segment
        raise KeyError(segment_id)

    def points(self, segment):
        axes = tuple(sorted(segment.axes()))
        selection = segment.selection()
        return [
            tuple(zip(axes, combo))
            for combo in grid([selection[axis] for axis in axes])
        ]

    def domain(self):
        hidden = tuple(sorted(self.hidden()))
        sizes = self.sizes()
        return [
            tuple(zip(hidden, combo))
            for combo in grid([tuple(range(sizes[axis])) for axis in hidden])
        ]

    def reading_axes(self, segment):
        """The labelled axes a segment reading is laid out on, sorted."""
        known = self.match()
        keep = set(self.output)
        axes = set()
        for term in segment.terms:
            axes.update(axis for axis in known[term].axes if axis in keep)
        if self.layout == "box":
            # A box fixes every eliminated index, so only output axes remain.
            axes.update(keep & set(self.sizes()))
        return tuple(sorted(axes))

    # -- validation ---------------------------------------------------
    def _validate(self):
        sizes = self.sizes()
        hidden = set(self.hidden())
        for axis in self.output:
            if axis not in sizes:
                raise ValueError(f"output axis {axis!r} is not declared")
        listed = set()
        for segment in self.segments:
            for axis, keys in segment.slices:
                if axis not in hidden:
                    raise ValueError(f"segment {segment.id!r} slices a surviving axis")
                if any(key >= sizes[axis] for key in keys):
                    raise ValueError(f"segment {segment.id!r} index out of range")
                listed.add(axis)
        if listed != hidden:
            raise ValueError("segments must slice exactly the eliminated axes")
        if self.layout == "box":
            self._validate_box()
        else:
            self._validate_split()

    def _validate_box(self):
        every = set(self.match())
        hidden = set(self.hidden())
        seen = {}
        for segment in self.segments:
            if set(segment.terms) != every:
                raise ValueError(
                    f"box segment {segment.id!r} must contract every input"
                )
            if set(segment.axes()) != hidden:
                raise ValueError(
                    f"box segment {segment.id!r} must slice every eliminated axis"
                )
            for key in self.points(segment):
                if key in seen:
                    raise ValueError("box segments overlap on the elimination domain")
                seen[key] = segment.id
        for key in self.domain():
            if key not in seen:
                raise ValueError(f"elimination point {dict(key)!r} is uncovered")

    def _validate_split(self):
        known = self.match()
        hidden = set(self.hidden())
        claimed = {}
        reached = {}
        for segment in self.segments:
            axes = set()
            for term in segment.terms:
                if term not in known:
                    raise ValueError(f"unknown term {term!r}")
                if term in claimed:
                    raise ValueError(f"term {term!r} claimed by two segments")
                claimed[term] = segment.id
                axes.update(known[term].axes)
            for axis in segment.axes():
                if axis not in axes:
                    raise ValueError(
                        f"segment {segment.id!r} slices an axis none of its terms reach"
                    )
                if axis in reached:
                    raise ValueError(f"axis {axis!r} reached by two segments")
                reached[axis] = segment.id
            for axis in axes & hidden:
                if axis not in segment.axes():
                    raise ValueError(
                        f"segment {segment.id!r} would leave axis {axis!r}"
                        " free; split segments must consume their own axes"
                    )
        if set(claimed) != set(known):
            raise ValueError("split segments must cover every input exactly once")
        if set(reached) != hidden:
            raise ValueError("split segments must reach every eliminated axis")

    # -- wire format --------------------------------------------------
    def encode(self):
        return {
            "id": self.id,
            "output": list(self.output),
            "layout": self.layout,
            "sources": [source.encode() for source in self.sources],
            "segments": [segment.encode() for segment in self.segments],
        }

    @classmethod
    def decode(cls, payload):
        return cls(
            payload["id"],
            tuple(payload["output"]),
            tuple(Source.decode(item) for item in payload["sources"]),
            payload["layout"],
            tuple(Segment.decode(item) for item in payload["segments"]),
        )


@dataclass(frozen=True)
class End:
    """One execution end: its segments, granted input versions and budget."""

    name: str
    segments: tuple
    grants: tuple
    budget: int

    def __post_init__(self):
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(self, "grants", tuple(self.grants))
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("end names must be nonempty strings")
        if not self.segments:
            raise ValueError("ends must own at least one segment")
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("end budgets must be nonnegative integers")
        names = [source.name for source in self.grants]
        if not names or len(set(names)) != len(names):
            raise ValueError("end grants must name distinct inputs")

    def grant(self, name):
        for source in self.grants:
            if source.name == name:
                return source
        raise KeyError(name)

    def encode(self):
        return {
            "name": self.name,
            "segments": list(self.segments),
            "grants": [source.encode() for source in self.grants],
            "budget": self.budget,
        }

    @classmethod
    def decode(cls, payload):
        return cls(
            payload["name"],
            tuple(payload["segments"]),
            tuple(Source.decode(item) for item in payload["grants"]),
            payload["budget"],
        )


@dataclass(frozen=True)
class Order:
    """A batch work order for exactly two ends."""

    batch: str
    samples: tuple
    ends: tuple

    def __post_init__(self):
        object.__setattr__(self, "samples", tuple(self.samples))
        object.__setattr__(self, "ends", tuple(self.ends))
        if not isinstance(self.batch, str) or not self.batch:
            raise ValueError("batches must be named")
        if len(self.ends) != 2:
            raise ValueError("a segmented batch requires exactly two ends")
        if len({end.name for end in self.ends}) != 2:
            raise ValueError("end names must differ")
        if not self.samples or len({s.id for s in self.samples}) != len(self.samples):
            raise ValueError("sample ids must be nonempty and unique")
        self._validate()

    def _validate(self):
        owner = {}
        for end in self.ends:
            for segment in end.segments:
                if segment in owner:
                    raise ValueError(f"segment {segment!r} assigned to two ends")
                owner[segment] = end.name
        for sample in self.samples:
            ids = {segment.id for segment in sample.segments}
            unassigned = ids - set(owner)
            if unassigned:
                raise ValueError(
                    f"sample {sample.id!r} has unassigned segments {sorted(unassigned)}"
                )
            known = sample.match()
            shared = set(sample.shared_names())
            versions = {}
            for end in self.ends:
                granted = {}
                for source in end.grants:
                    if source.name not in known:
                        # A grant may belong to another sample's inputs.
                        continue
                    if known[source.name] != source:
                        raise ValueError(
                            f"grant {source.name!r} conflicts with the declared version"
                        )
                    granted[source.name] = source
                needed = {
                    term
                    for segment in sample.segments
                    if segment.id in end.segments
                    for term in segment.terms
                }
                absent = needed - set(granted)
                if absent:
                    raise ValueError(
                        f"end {end.name!r} lacks input versions for {sorted(absent)}"
                    )
                for name in shared & set(granted):
                    versions.setdefault(name, set()).add(granted[name].version)
            for name, seen in versions.items():
                if len(seen) > 1:
                    raise ValueError(
                        f"shared input {name!r} granted at {sorted(seen)}"
                        " to different ends"
                    )

    def end(self, name):
        for end in self.ends:
            if end.name == name:
                return end
        raise KeyError(name)

    def sample(self, sample_id):
        for sample in self.samples:
            if sample.id == sample_id:
                return sample
        raise KeyError(sample_id)

    def segments(self):
        return tuple(segment for end in self.ends for segment in end.segments)

    def encode(self):
        return {
            "batch": self.batch,
            "ends": [end.encode() for end in self.ends],
            "samples": [sample.encode() for sample in self.samples],
        }

    def digest(self):
        blob = json.dumps(self.encode(), sort_keys=True, separators=(",", ":"))
        return sha256(blob.encode()).hexdigest()

    @classmethod
    def decode(cls, payload):
        return cls(
            payload["batch"],
            tuple(Sample.decode(item) for item in payload["samples"]),
            tuple(End.decode(item) for item in payload["ends"]),
        )

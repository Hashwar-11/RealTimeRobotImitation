"""Spatial map maintaining localized 3D objects, workspace boundaries, and freshness checks."""

from __future__ import annotations

from spatial.spatial_types import LocalizedObject, WorkspaceBounds


class SpatialMap:
    """Maintains current metric 3D object estimates with explicit staleness rejection."""

    def __init__(
        self,
        *,
        workspace: WorkspaceBounds | None = None,
        max_stale_age_s: float = 1.5,
    ) -> None:
        self.workspace = workspace or WorkspaceBounds()
        self.max_stale_age_s = float(max_stale_age_s)
        self._objects: dict[int, LocalizedObject] = {}

    def update(self, objects: list[LocalizedObject], *, now_s: float | None = None) -> None:
        for obj in objects:
            self._objects[obj.track_id] = obj
        if now_s is not None:
            self.prune_stale(now_s)

    def clear(self) -> None:
        self._objects.clear()

    def prune_stale(self, now_s: float) -> int:
        stale_ids = [
            tid
            for tid, obj in self._objects.items()
            if (float(now_s) - obj.timestamp_s) > self.max_stale_age_s
        ]
        for tid in stale_ids:
            del self._objects[tid]
        return len(stale_ids)

    def list_objects(
        self,
        *,
        now_s: float | None = None,
        require_metric_valid: bool = True,
    ) -> list[LocalizedObject]:
        out: list[LocalizedObject] = []
        for obj in self._objects.values():
            if now_s is not None and (float(now_s) - obj.timestamp_s) > self.max_stale_age_s:
                continue
            if require_metric_valid and not obj.metric_valid:
                continue
            out.append(obj)
        out.sort(key=lambda o: o.distance_from_base_m)
        return out

    def get(self, track_id: int, *, now_s: float | None = None) -> LocalizedObject | None:
        obj = self._objects.get(track_id)
        if obj is None:
            return None
        if now_s is not None and (float(now_s) - obj.timestamp_s) > self.max_stale_age_s:
            return None
        return obj

    def query(
        self,
        *,
        object_class: str | None = None,
        color: str | None = None,
        spatial: str | None = None,
        now_s: float | None = None,
        require_metric_valid: bool = True,
    ) -> list[LocalizedObject]:
        cands = self.list_objects(now_s=now_s, require_metric_valid=require_metric_valid)
        if object_class and object_class.lower() not in ("object", "thing", "item"):
            c_low = object_class.lower().strip()
            cands = [o for o in cands if o.object_class.lower() == c_low]
        if color:
            col_low = color.lower().strip()
            cands = [o for o in cands if o.color.lower() == col_low]
        if spatial:
            sp = spatial.lower().strip()
            if sp in ("nearest", "closest") and cands:
                cands = [min(cands, key=lambda o: o.distance_from_base_m)]
            elif sp == "left" and cands:
                # Robot base +Y is robot left.
                cands = sorted(cands, key=lambda o: o.position_base_m[1], reverse=True)
            elif sp == "right" and cands:
                cands = sorted(cands, key=lambda o: o.position_base_m[1])
        return cands

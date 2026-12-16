"""Persistent scene object registry storing current tracked objects and optional range estimates."""

from __future__ import annotations

from perception.perception_types import SceneObjectSummary, TrackedObject


class ObjectRegistry:
    """Thread-safe/deterministic store converting raw tracks into structured scene summaries."""

    def __init__(self) -> None:
        self._objects: dict[int, SceneObjectSummary] = {}

    def clear(self) -> None:
        self._objects.clear()

    def update(
        self,
        tracks: list[TrackedObject],
        *,
        image_width: int,
        image_height: int,
        distances_by_track: dict[int, float] | None = None,
    ) -> list[SceneObjectSummary]:
        w = float(max(image_width, 1))
        h = float(max(image_height, 1))
        self._objects.clear()
        for tr in tracks:
            cx, cy = tr.center_xy
            nx = cx / w
            ny = cy / h
            # From the robot camera's viewpoint: nx < 0.38 is image-left, nx > 0.62 is image-right.
            if nx < 0.38:
                hreg = "left"
            elif nx > 0.62:
                hreg = "right"
            else:
                hreg = "center"
            dist_m = distances_by_track.get(tr.track_id) if distances_by_track else None
            summary = SceneObjectSummary(
                track_id=tr.track_id,
                object_class=tr.object_class,
                color=tr.color,
                confidence=tr.confidence,
                bbox_xyxy=tr.bbox_xyxy,
                center_norm_xy=(nx, ny),
                visible=tr.visible,
                last_seen_s=tr.last_seen_s,
                distance_m=dist_m,
                horizontal_region=hreg,
                support_surface="table" if tr.object_class in ("bottle", "cup", "box", "can", "book") else None,
            )
            self._objects[tr.track_id] = summary
        return self.list_objects()

    def list_objects(self, *, visible_only: bool = False) -> list[SceneObjectSummary]:
        objs = list(self._objects.values())
        if visible_only:
            objs = [o for o in objs if o.visible]
        objs.sort(key=lambda o: o.track_id)
        return objs

    def get(self, track_id: int) -> SceneObjectSummary | None:
        return self._objects.get(track_id)

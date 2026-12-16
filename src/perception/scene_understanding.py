"""Scene understanding & target disambiguation (never guesses arbitrarily on ambiguity)."""

from __future__ import annotations

from perception.object_registry import ObjectRegistry
from perception.perception_types import SceneObjectSummary, SceneQueryResult


class SceneUnderstanding:
    """Resolves symbolic object queries against currently observed scene summaries."""

    def __init__(self, registry: ObjectRegistry) -> None:
        self.registry = registry

    def query(
        self,
        *,
        object_class: str | None = None,
        color: str | None = None,
        spatial: str | None = None,  # "nearest" | "closest" | "left" | "right"
        support_surface: str | None = None,
        visible_only: bool = True,
    ) -> SceneQueryResult:
        candidates = self.registry.list_objects(visible_only=visible_only)
        if not candidates:
            return SceneQueryResult(found=False, reason="no_objects_visible_in_scene")

        if object_class and object_class.lower() not in ("object", "thing", "item"):
            cls_norm = object_class.lower().strip()
            candidates = [c for c in candidates if c.object_class.lower() == cls_norm]
        if not candidates:
            return SceneQueryResult(
                found=False,
                reason=f"no_matching_class:{object_class}",
            )

        if color:
            col_norm = color.lower().strip()
            candidates = [c for c in candidates if c.color.lower() == col_norm]
        if not candidates:
            return SceneQueryResult(
                found=False,
                reason=f"no_matching_color:{color}_for_{object_class or 'object'}",
            )

        if support_surface:
            surf_norm = support_surface.lower().strip()
            candidates = [c for c in candidates if (c.support_surface or "").lower() == surf_norm]
        if not candidates:
            return SceneQueryResult(found=False, reason=f"no_objects_on:{support_surface}")

        if spatial:
            sp = spatial.lower().strip()
            if sp in ("nearest", "closest"):
                ranged = [c for c in candidates if c.distance_m is not None]
                if not ranged:
                    return SceneQueryResult(
                        found=False,
                        candidates=candidates,
                        clarification_prompt="Distance information is unavailable to identify the nearest object.",
                        reason="distance_unavailable_for_nearest_query",
                    )
                nearest = min(ranged, key=lambda c: float(c.distance_m or 1e9))
                return SceneQueryResult(
                    found=True,
                    selected=nearest,
                    candidates=[nearest],
                    reason="selected_nearest_object",
                )
            if sp == "left":
                left_cands = [c for c in candidates if c.center_norm_xy[0] < 0.5]
                candidates = left_cands or [min(candidates, key=lambda c: c.center_norm_xy[0])]
            elif sp == "right":
                right_cands = [c for c in candidates if c.center_norm_xy[0] > 0.5]
                candidates = right_cands or [max(candidates, key=lambda c: c.center_norm_xy[0])]

        if len(candidates) == 1:
            return SceneQueryResult(
                found=True,
                selected=candidates[0],
                candidates=candidates,
                reason="unique_match",
            )

        # Multiple ambiguous candidates match the query -> ask for clarification rather than guessing.
        descs = ", ".join(c.describe() for c in candidates[:5])
        return SceneQueryResult(
            found=False,
            ambiguous=True,
            selected=None,
            candidates=candidates,
            clarification_prompt=f"Multiple matching objects are visible ({descs}). Which one do you want?",
            reason=f"ambiguous_multiple_matches:{len(candidates)}",
        )

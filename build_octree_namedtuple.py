
import numpy as np
from collections import namedtuple

Node = namedtuple(
    "Node",
    ["center", "size", "count", "com", "points", "children"]
)

def build_octree(points, center, size, depth=0, max_depth=5,
                 leaf_capacity=1):

    # Stop if this is a leaf node.
    if (len(points) == 0 or depth >= max_depth
            or len(points) <= leaf_capacity):
        return Node(
            center=center,
            size=size,
            count=len(points),
            com=points.mean(axis=0) if len(points) else None,
            points=points,
            children=()
        )

    octant = (
        (points[:, 0] >= center[0]).astype(int) * 4
        + (points[:, 1] >= center[1]).astype(int) * 2
        + (points[:, 2] >= center[2]).astype(int)
    )

    child_size = size / 2
    children = []

    for k in range(8):
        mask = octant == k

        child_center = center + np.array([
            child_size / 2 if k & 4 else -child_size / 2,
            child_size / 2 if k & 2 else -child_size / 2,
            child_size / 2 if k & 1 else -child_size / 2,
        ])

        children.append(
            build_octree(
                points[mask],
                child_center,
                child_size,
                depth + 1,
                max_depth,
                leaf_capacity
            )
        )

    return Node(
        center=center,
        size=size,
        count=len(points),
        com=points.mean(axis=0),
        points=points,
        children=tuple(children)
    )

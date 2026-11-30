"""Route schematic connections through open orthogonal channels."""

import heapq
from itertools import count


def port(node, side, offset=.5):
    if side == "left":
        return (node["x"], node["y"] + node["h"] * offset)
    if side == "right":
        return (node["x"] + node["w"], node["y"] + node["h"] * offset)
    if side == "top":
        return (node["x"] + node["w"] * offset, node["y"])
    return (node["x"] + node["w"] * offset, node["y"] + node["h"])


def default_path(edge, nodes):
    source_side = edge.get("fromPort", "bottom")
    target_side = edge.get("toPort", "top")
    start = port(nodes[edge["from"]], source_side, edge.get("fromOffset", .5))
    end = port(nodes[edge["to"]], target_side, edge.get("toOffset", .5))
    if "points" in edge:
        return [start, *(tuple(point) for point in edge["points"]), end]
    if start[0] == end[0] or start[1] == end[1]:
        return [start, end]
    source_vertical = source_side in {"top", "bottom"}
    target_vertical = target_side in {"top", "bottom"}
    if source_vertical and target_vertical:
        middle = (start[1] + end[1]) / 2
        return [start, (start[0], middle), (end[0], middle), end]
    if not source_vertical and not target_vertical:
        middle = (start[0] + end[0]) / 2
        return [start, (middle, start[1]), (middle, end[1]), end]
    elbow = (start[0], end[1]) if source_vertical else (end[0], start[1])
    return [start, elbow, end]


def segment_hits(first, second, rectangle, margin=0):
    x, y, w, h = (rectangle[key] for key in ("x", "y", "w", "h"))
    left, right = x - margin, x + w + margin
    top, bottom = y - margin, y + h + margin
    if first[0] == second[0]:
        return left < first[0] < right and max(min(first[1], second[1]), top) < min(max(first[1], second[1]), bottom)
    if first[1] == second[1]:
        return top < first[1] < bottom and max(min(first[0], second[0]), left) < min(max(first[0], second[0]), right)
    return True


def unsafe(points, obstacles):
    return any(segment_hits(first, second, node) for first, second in zip(points, points[1:]) for node in obstacles)


def simplify(points):
    clean = []
    for point in points:
        if clean and point == clean[-1]:
            continue
        while len(clean) >= 2:
            first, middle = clean[-2:]
            vertical = first[0] == middle[0] == point[0]
            horizontal = first[1] == middle[1] == point[1]
            forward = (middle[0] - first[0]) * (point[0] - middle[0]) + (middle[1] - first[1]) * (point[1] - middle[1]) >= 0
            if not ((vertical or horizontal) and forward):
                break
            clean.pop()
        clean.append(point)
    return clean


def ports_valid(points, edge):
    clean = simplify(points)
    if len(clean) < 2:
        return False
    outward = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}
    for endpoint, neighbor, side in ((clean[0], clean[1], edge.get("fromPort", "bottom")),
                                      (clean[-1], clean[-2], edge.get("toPort", "top"))):
        dx, dy = neighbor[0] - endpoint[0], neighbor[1] - endpoint[1]
        ox, oy = outward[side]
        if dx * oy - dy * ox != 0 or dx * ox + dy * oy <= 0:
            return False
    return True


def find_path(graph, edge, nodes):
    start_side = edge.get("fromPort", "bottom")
    end_side = edge.get("toPort", "top")
    start = port(nodes[edge["from"]], start_side, edge.get("fromOffset", .5))
    end = port(nodes[edge["to"]], end_side, edge.get("toOffset", .5))
    directions = {"left": (-8, 0), "right": (8, 0), "top": (0, -8), "bottom": (0, 8)}
    dx, dy = directions[start_side]
    start_channel = (start[0] + dx, start[1] + dy)
    dx, dy = directions[end_side]
    end_channel = (end[0] + dx, end[1] + dy)
    obstacles = [node for node in graph["nodes"] if node.get("kind") != "label"]
    xs = {start_channel[0], end_channel[0], 6, graph["width"] - 6}
    ys = {start_channel[1], end_channel[1], 6, graph["height"] - 6}
    for node in obstacles:
        xs.update((node["x"] - 9, node["x"] + node["w"] + 9))
        ys.update((node["y"] - 9, node["y"] + node["h"] + 9))
    xs = sorted(x for x in xs if 0 <= x <= graph["width"])
    ys = sorted(y for y in ys if 0 <= y <= graph["height"])
    if start_channel[0] not in xs or start_channel[1] not in ys or end_channel[0] not in xs or end_channel[1] not in ys:
        raise ValueError(f"A connection port needs a 8px exterior channel: {edge['from']} -> {edge['to']}")
    start_index = (xs.index(start_channel[0]), ys.index(start_channel[1]), -1)
    end_index = (xs.index(end_channel[0]), ys.index(end_channel[1]))
    queue = []
    serial = count()
    distances = {start_index: 0}
    previous = {}
    heapq.heappush(queue, (0, next(serial), start_index))
    allowed_segments = {}
    final = None
    while queue:
        _, _, current = heapq.heappop(queue)
        ix, iy, axis = current
        if (ix, iy) == end_index:
            final = current
            break
        for jx, jy, next_axis in ((ix - 1, iy, 0), (ix + 1, iy, 0), (ix, iy - 1, 1), (ix, iy + 1, 1)):
            if not (0 <= jx < len(xs) and 0 <= jy < len(ys)):
                continue
            key = (min(ix, jx), min(iy, jy), next_axis)
            first, second = (xs[ix], ys[iy]), (xs[jx], ys[jy])
            if key not in allowed_segments:
                allowed_segments[key] = not any(segment_hits(first, second, node, 4) for node in obstacles)
            if not allowed_segments[key]:
                continue
            distance = distances[current] + abs(first[0] - second[0]) + abs(first[1] - second[1])
            if axis != -1 and axis != next_axis:
                distance += 18
            target = (jx, jy, next_axis)
            if distance >= distances.get(target, float("inf")):
                continue
            distances[target] = distance
            previous[target] = current
            heuristic = abs(xs[jx] - end_channel[0]) + abs(ys[jy] - end_channel[1])
            heapq.heappush(queue, (distance + heuristic, next(serial), target))
    if final is None:
        raise ValueError(f"No clear orthogonal route for {edge['from']} -> {edge['to']}")
    channel = []
    cursor = final
    while True:
        channel.append((xs[cursor[0]], ys[cursor[1]]))
        if cursor == start_index:
            break
        cursor = previous[cursor]
    points = simplify([start, *reversed(channel), end])
    unrelated = [node for node in obstacles if node["id"] not in {edge["from"], edge["to"]}]
    if unsafe(points, unrelated):
        raise ValueError(f"Endpoint port is obstructed for {edge['from']} -> {edge['to']}")
    return points


def prepare_routes(graph):
    nodes = {node["id"]: node for node in graph["nodes"]}
    for edge in graph["edges"]:
        points = default_path(edge, nodes)
        obstacles = [node for node in graph["nodes"] if node["id"] not in {edge["from"], edge["to"]} and node.get("kind") != "label"]
        if unsafe(points, obstacles) or not ports_valid(points, edge):
            points = find_path(graph, edge, nodes)
            edge["points"] = [list(point) for point in points[1:-1]]
            # An automatic reroute changes the center of the connection.
            edge.pop("labelX", None)
            edge.pop("labelY", None)
    return graph

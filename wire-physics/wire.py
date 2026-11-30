from dataclasses import dataclass
from math import hypot

from physics import ANCHOR_POSITION, PLAYER_MASS, WIRE_MASS, WIRE_MAX_LENGTH, Particle


@dataclass
class Wire:
    first: Particle
    second: Particle
    target_length: float = WIRE_MAX_LENGTH / 2
    attached: bool = True


def link_geometry(first: Particle, second: Particle):
    x1, y1 = first.position
    x2, y2 = second.position
    dx, dy = x2 - x1, y2 - y1
    distance = hypot(dx, dy)
    if distance == 0:
        return distance, (1.0, 0.0)
    return distance, (dx / distance, dy / distance)


def solve_distance_constraint(first: Particle, second: Particle, target_length: float):
    w1, w2 = first.inverse_mass, second.inverse_mass
    total_weight = w1 + w2
    if total_weight == 0:
        return

    distance, (rx, ry) = link_geometry(first, second)
    error = distance - target_length
    if w1:
        move = error * (w1 / total_weight)
        x, y = first.position
        first.position = (x + move * rx, y + move * ry)
    if w2:
        move = error * (w2 / total_weight)
        x, y = second.position
        second.position = (x - move * rx, y - move * ry)


def solve_wire_velocity(first: Particle, second: Particle, direction: tuple[float, float]):
    w1, w2 = first.inverse_mass, second.inverse_mass
    total_weight = w1 + w2
    if total_weight == 0:
        return

    vx1, vy1 = first.velocity if w1 else (0.0, 0.0)
    vx2, vy2 = second.velocity if w2 else (0.0, 0.0)
    rx, ry = direction
    radial_speed = (vx2 - vx1) * rx + (vy2 - vy1) * ry

    if w1:
        change = radial_speed * (w1 / total_weight)
        first.velocity = (vx1 + change * rx, vy1 + change * ry)
    if w2:
        change = radial_speed * (w2 / total_weight)
        second.velocity = (vx2 - change * rx, vy2 - change * ry)


def reset_chain(segment_count, position, velocity=(0.0, 0.0), player_attached=True):
    ax, ay = ANCHOR_POSITION
    x, y = position
    dx, dy = x - ax, y - ay
    joint_count = segment_count - 1
    joint_mass = WIRE_MASS / joint_count if joint_count else 0.0
    particles = [Particle(ANCHOR_POSITION, is_fixed=True)]
    for index in range(1, segment_count):
        fraction = index / segment_count
        particles.append(Particle((ax + dx * fraction, ay + dy * fraction), mass=joint_mass))
    particles.append(Particle(position, velocity=velocity, mass=PLAYER_MASS))

    link_length = hypot(dx, dy) / segment_count
    wires = [Wire(first, second, link_length) for first, second in zip(particles, particles[1:])]
    wires[-1].attached = player_attached
    return particles, wires


def total_wire_length(wires):
    return sum(wire.target_length for wire in wires)


def solve_positions(active_wires, player, floor_center, iterations):
    for _ in range(iterations):
        for wire in active_wires:
            solve_distance_constraint(wire.first, wire.second, wire.target_length)
        x, y = player.position
        if y > floor_center:
            player.position = (x, floor_center)


def solve_velocities(active_wires, player, floor_center, iterations):
    directions = [(wire, link_geometry(wire.first, wire.second)[1]) for wire in active_wires]
    on_floor = player.position[1] >= floor_center
    if on_floor:
        player.velocity = (0.0, 0.0)
    for _ in range(iterations):
        for wire, direction in directions:
            solve_wire_velocity(wire.first, wire.second, direction)
        if on_floor:
            player.velocity = (0.0, 0.0)

from time import perf_counter_ns

from debug import measure_link_errors, summarize_step
from physics import (
    CONSTRAINT_ITERATIONS,
    FLOOR_Y,
    PLAYER_RADIUS,
    integrate_particle,
    reconstruct_velocities,
)
from wire import solve_positions


def update_physics(particles, wires, dt, air_resistance=False, iterations=CONSTRAINT_ITERATIONS):
    step_start = perf_counter_ns()
    previous_positions = [particle.position for particle in particles]
    for particle in particles:
        integrate_particle(particle, dt, air_resistance)

    errors_before = measure_link_errors(wires)
    player = particles[-1]
    floor_center = FLOOR_Y - PLAYER_RADIUS
    active_wires = [wire for wire in wires if wire.attached]
    distance_start = perf_counter_ns()
    solve_positions(active_wires, player, floor_center, iterations)

    distance_ns = perf_counter_ns() - distance_start
    errors_after = measure_link_errors(wires)
    reconstruct_velocities(particles, previous_positions, dt)
    if player.position[1] >= floor_center:
        player.velocity = (0.0, 0.0)

    physics_ns = perf_counter_ns() - step_start
    return summarize_step(wires, errors_before, errors_after, physics_ns, distance_ns)

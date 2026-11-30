import csv
from dataclasses import dataclass
from datetime import datetime
from math import dist

import pygame

import physics
from physics import FLOOR_Y
from wire import total_wire_length

SAMPLE_STEPS = 120
ALGORITHM = "PBD"
TEXT_COLOR = (224, 229, 240)


@dataclass(frozen=True)
class StepMeasurement:
    errors_before: tuple[float, ...]
    errors_after: tuple[float, ...]
    max_before: float
    max_after: float
    mean_after: float
    relative_after: float
    physics_ns: int
    distance_ns: int


def measure_link_errors(wires):
    return tuple(dist(wire.first.position, wire.second.position) - wire.target_length for wire in wires)


def summarize_step(wires, errors_before, errors_after, physics_ns, distance_ns):
    absolute_after = tuple(map(abs, errors_after))
    total_error = sum(absolute_after)
    total_length = total_wire_length(wires)
    return StepMeasurement(
        errors_before, errors_after, max(map(abs, errors_before)), max(absolute_after),
        total_error / len(wires), total_error / total_length if total_length else 0.0,
        physics_ns, distance_ns,
    )


def summarize_samples(samples):
    count = len(samples)
    summary = {
        "max_error_before_px": max(sample.max_before for sample in samples),
        "max_error_after_px": max(sample.max_after for sample in samples),
        "mean_error_after_px": sum(sample.mean_after for sample in samples) / count,
        "mean_relative_error_after_pct": 100 * sum(sample.relative_after for sample in samples) / count,
    }
    for name, timings in (
        ("physics", [sample.physics_ns for sample in samples]),
        ("distance", [sample.distance_ns for sample in samples]),
    ):
        summary[f"mean_{name}_ms"] = sum(timings) / count / 1e6
        summary[f"max_{name}_ms"] = max(timings) / 1e6
    return summary


def save_experiment(path, configuration, samples):
    row = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "algorithm": ALGORITHM,
        **configuration,
        "sample_steps": len(samples),
        **summarize_samples(samples),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(row))
        if output.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def export_measurements(simulation, path):
    samples = simulation.samples
    if not samples:
        return "No physics samples to export"

    x, y = simulation.start_position
    vx, vy = simulation.initial_velocity
    wires = simulation.wires
    configuration = {
        "segments": len(wires),
        "particles": len(simulation.particles),
        "attached_segments": sum(wire.attached for wire in wires),
        "iterations_per_pass": simulation.iterations,
        "fixed_dt_s": physics.PHYSICS_DT,
        "air_resistance": "ON" if simulation.air_resistance else "OFF",
        "damping_per_s": physics.DAMPING,
        "gravity_y_px_s2": physics.GRAVITY[1],
        "total_length_px": total_wire_length(wires),
        "wire_mass": physics.WIRE_MASS if len(wires) > 1 else 0.0,
        "player_mass": physics.PLAYER_MASS,
        "initial_x_px": x,
        "initial_y_px": y,
        "initial_vx_px_s": vx,
        "initial_vy_px_s": vy,
        "first_step": simulation.step_index - len(samples) + 1,
        "last_step": simulation.step_index,
    }
    try:
        save_experiment(path, configuration, samples)
    except OSError as error:
        return f"CSV export failed: {error.strerror or error}"
    return f"Saved {len(samples)} steps to {path.name}"


def mechanical_energy(particles):
    energy = 0.0
    for particle in particles:
        if not particle.is_fixed:
            vx, vy = particle.velocity
            height = FLOOR_Y - particle.position[1]
            energy += particle.mass * (0.5 * (vx * vx + vy * vy) + physics.GRAVITY[1] * height)
    return energy


def draw_debug_info(window, font, simulation):
    samples = simulation.samples
    max_error = "--"
    physics_time = "--"
    if samples:
        max_error = f"{samples[-1].max_after:.6f}"
        mean_physics_ms = sum(sample.physics_ns for sample in samples) / len(samples) / 1e6
        physics_time = f"{mean_physics_ms:.3f}"

    energy_delta = "--"
    if simulation.initial_energy:
        current_energy = mechanical_energy(simulation.particles)
        relative_change = (current_energy - simulation.initial_energy) / simulation.initial_energy
        energy_delta = f"{relative_change:+.2%}"

    lines = [
        ALGORITHM,
        f"Segments: {len(simulation.wires)}",
        f"Iterations: {simulation.iterations}",
        f"Max Error: {max_error} px",
        f"Physics Time: {physics_time} ms",
        f"Wind Drag: {'ON' if simulation.air_resistance else 'OFF'}",
        f"Energy Δ: {energy_delta}",
    ]

    labels = [font.render(line, True, TEXT_COLOR) for line in lines]
    line_height = font.get_linesize() + 2
    panel = pygame.Rect(
        16, 16, max(label.get_width() for label in labels) + 24, len(labels) * line_height + 16
    )
    pygame.draw.rect(window, (18, 18, 26), panel, border_radius=8)
    for index, label in enumerate(labels):
        window.blit(label, (panel.x + 12, panel.y + 8 + index * line_height))

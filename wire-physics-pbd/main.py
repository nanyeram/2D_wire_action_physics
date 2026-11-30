from collections import deque
from pathlib import Path

import pygame

import physics
from debug import ALGORITHM, SAMPLE_STEPS, draw_debug_info, export_measurements, mechanical_energy
from simulation import update_physics
from wire import reset_chain

RENDER_FPS = 60
MAX_FRAME_DT = 0.25
SEGMENT_COUNTS = (1, 2, 5, 10, 20)
DEFAULT_SEGMENT_COUNT = 2
SEGMENT_KEYS = dict(zip((pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4), SEGMENT_COUNTS))
ITERATION_COUNTS = (1, 5, 10, 20)
EXPERIMENT_CSV = Path(__file__).with_name("results") / "wire_experiments.csv"
JOINT_RADIUS = 5
HORIZONTAL_LAUNCH_VELOCITY = (280.0, 0.0)  # px/s
BACKGROUND_COLOR = (0, 0, 0)
ANCHOR_COLOR = (255, 255, 255)
PLAYER_COLOR = (255, 255, 255)
WIRE_COLOR = (185, 192, 211)
FLOOR_COLOR = (123, 130, 151)


class Simulation:
    def __init__(self):
        self.start_position = physics.START_POSITION
        self.initial_velocity = (0.0, 0.0)
        self.iterations = physics.CONSTRAINT_ITERATIONS
        self.air_resistance = False
        self.started = False
        self.samples = deque(maxlen=SAMPLE_STEPS)
        self.reset(DEFAULT_SEGMENT_COUNT)

    def clear_measurements(self):
        self.samples.clear()

    def reset(self, segment_count, player_attached=True):
        self.particles, self.wires = reset_chain(
            segment_count, self.start_position, self.initial_velocity, player_attached
        )
        self.initial_energy = mechanical_energy(self.particles)
        self.clear_measurements()
        self.step_index = 0
        self.accumulator = 0.0

    def advance(self, frame_dt):
        if not self.started:
            return

        self.accumulator += min(frame_dt, MAX_FRAME_DT)
        while self.accumulator >= physics.PHYSICS_DT:
            sample = update_physics(
                self.particles, self.wires, physics.PHYSICS_DT, self.air_resistance, self.iterations
            )
            self.samples.append(sample)
            self.step_index += 1
            self.accumulator -= physics.PHYSICS_DT


def handle_key(event, simulation):
    key = event.key
    segment_count = len(simulation.wires)
    if key in SEGMENT_KEYS:
        selected = SEGMENT_KEYS[key]
        return selected if selected != segment_count else None

    if key in (pygame.K_SPACE, pygame.K_r):
        if key == pygame.K_SPACE:
            shifted = getattr(event, "mod", 0) & pygame.KMOD_SHIFT
            simulation.initial_velocity = HORIZONTAL_LAUNCH_VELOCITY if shifted else (0.0, 0.0)
        simulation.started = True
        return segment_count

    if key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
        index = ITERATION_COUNTS.index(simulation.iterations)
        direction = -1 if key == pygame.K_LEFTBRACKET else 1
        selected = max(0, min(len(ITERATION_COUNTS) - 1, index + direction))
        if selected != index:
            simulation.iterations = ITERATION_COUNTS[selected]
            simulation.clear_measurements()
    elif key == pygame.K_d:
        simulation.air_resistance = not simulation.air_resistance
        simulation.clear_measurements()
    elif key == pygame.K_e:
        print(export_measurements(simulation, EXPERIMENT_CSV))
    return None


def handle_input(event, simulation):
    if event.type == pygame.KEYDOWN:
        return handle_key(event, simulation)
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and not simulation.started:
        x, y = event.pos
        radius = physics.PLAYER_RADIUS
        if (
            radius <= x <= physics.WIDTH - radius
            and radius <= y <= physics.FLOOR_Y - radius
            and (x, y) != physics.ANCHOR_POSITION
        ):
            simulation.start_position = (x, y)
            return len(simulation.wires)
    return None


def draw_scene(window, particles, wires):
    window.fill(BACKGROUND_COLOR)
    pygame.draw.line(window, FLOOR_COLOR, (0, physics.FLOOR_Y), (physics.WIDTH - 1, physics.FLOOR_Y), 2)
    for wire in wires:
        if wire.attached:
            first_center = tuple(map(round, wire.first.position))
            second_center = tuple(map(round, wire.second.position))
            pygame.draw.line(window, WIRE_COLOR, first_center, second_center, 2)
    pygame.draw.circle(window, ANCHOR_COLOR, tuple(map(round, particles[0].position)), 7)
    for joint in particles[1:-1]:
        pygame.draw.circle(window, WIRE_COLOR, tuple(map(round, joint.position)), JOINT_RADIUS)
    pygame.draw.circle(window, PLAYER_COLOR, tuple(map(round, particles[-1].position)), physics.PLAYER_RADIUS)


def main():
    pygame.init()
    window = pygame.display.set_mode((physics.WIDTH, physics.HEIGHT))
    pygame.display.set_caption(f"Wire Action Physics Engine ({ALGORITHM})")
    clock = pygame.time.Clock()
    debug_font = pygame.font.Font(None, 22)
    simulation = Simulation()

    running = True
    while running:
        frame_dt = clock.tick(RENDER_FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                running = False
                break
            segment_count = handle_input(event, simulation)
            if segment_count is not None:
                simulation.reset(segment_count, simulation.wires[-1].attached)
                frame_dt = 0.0

        if not running:
            break

        simulation.advance(frame_dt)
        draw_scene(window, simulation.particles, simulation.wires)
        draw_debug_info(window, debug_font, simulation)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

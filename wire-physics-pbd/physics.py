from dataclasses import dataclass
from math import isfinite

WIDTH, HEIGHT = 1280, 720
PHYSICS_DT = 1.0 / 120.0


ANCHOR_POSITION = (WIDTH // 2, HEIGHT // 4)
WIRE_MAX_LENGTH = 360.0  # 와이어 기본 길이
CONSTRAINT_ITERATIONS = 10
WIRE_MASS = 1.0
PLAYER_MASS = 1.0
START_DIRECTION = (3 / 5, 4 / 5) 
START_POSITION = (
    ANCHOR_POSITION[0] + START_DIRECTION[0] * WIRE_MAX_LENGTH,
    ANCHOR_POSITION[1] + START_DIRECTION[1] * WIRE_MAX_LENGTH,
)
PLAYER_RADIUS = 18
FLOOR_Y = HEIGHT - 64
GRAVITY = (0.0, 9.8 * 50.0)
DAMPING = 0.1  # 공기저항 계수


@dataclass
class Particle:
    position: tuple[float, float]
    velocity: tuple[float, float] = (0.0, 0.0)
    mass: float = 1.0
    is_fixed: bool = False
    acceleration: tuple[float, float] = GRAVITY

    def __post_init__(self):
        if not isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Particle mass must be finite and positive")

    @property
    def inverse_mass(self):
        return 0.0 if self.is_fixed else 1.0 / self.mass


def integrate_particle(particle: Particle, dt, air_resistance=False):
    if particle.is_fixed:
        return

    x, y = particle.position
    vx, vy = particle.velocity
    ax, ay = particle.acceleration

    if air_resistance:
        ax -= DAMPING * vx
        ay -= DAMPING * vy

    # Semi-Implicit Euler
    vx += ax * dt
    vy += ay * dt
    x += vx * dt
    y += vy * dt
    particle.position = (x, y)
    particle.velocity = (vx, vy)


def reconstruct_velocities(particles, previous_positions, dt):
    for particle, (previous_x, previous_y) in zip(particles, previous_positions):
        if particle.is_fixed:
            particle.velocity = (0.0, 0.0)
            continue
        x, y = particle.position
        particle.velocity = ((x - previous_x) / dt, (y - previous_y) / dt)

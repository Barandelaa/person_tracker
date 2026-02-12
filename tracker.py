"""
Módulo de tracking reutilizable
Exporta clases principales para usar en otros proyectos

Basado en técnicas de lec07_code
"""

from people_counter import (
    KalmanTracker2D,
    PersonTrack,
    PeopleCounter
)

__all__ = [
    'KalmanTracker2D',
    'PersonTrack', 
    'PeopleCounter'
]

__version__ = '1.0.0'

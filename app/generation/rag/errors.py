"""Errores del pipeline RAG de la Sesión 9.

Cada etapa lanza su propia subclase: la capa HTTP la traduce al status que
corresponde y el log registra un `error_type` con significado, en lugar de un
`Exception` genérico.

Basado en app/generation/rag/errors.py del curso (session_09_live).
"""


class RagError(Exception):
    """Base de todos los errores del pipeline RAG."""


class ReformulationError(RagError):
    """Falló la comprensión de la consulta, incluso con el fallback de reescritura."""


class RetrievalError(RagError):
    """No se pudo consultar el vector store (base caída, conexión, embedding)."""


class GenerationError(RagError):
    """La llamada al LLM de generación falló sin recuperación."""


class MalformedEstimateError(RagError):
    """La estimación sigue siendo incoherente después del reintento de reparación."""

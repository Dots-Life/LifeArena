"""Archive failures are infrastructure failures after model execution."""


class ArchiveCollectionError(RuntimeError):
    """Finished sandbox work could not be preserved; never retry the model."""

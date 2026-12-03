class GuestPrepError(Exception):
    """A problem we can show on the upload page."""


class NoTextError(GuestPrepError):
    pass


class MissingKeyError(GuestPrepError):
    pass

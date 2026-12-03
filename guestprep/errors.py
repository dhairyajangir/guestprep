class GuestPrepError(Exception):
    """A problem we can show on the upload page."""


class NoTextError(GuestPrepError):
    pass


class MissingKeyError(GuestPrepError):
    pass


class IncompleteBrief(GuestPrepError):
    """The draft is missing a part the page requires. `missing` names the gaps."""

    def __init__(self, missing: list[str]):
        self.missing = missing
        super().__init__("Missing " + "; ".join(missing) + ".")

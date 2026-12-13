"""Custom exception hierarchy for ssclab."""


class LPException(Exception):
    """Exception raised for Linear / Mixed-Integer Programming formulation errors."""


class ParseException(LPException):
    """Syntax or format error encountered while parsing a problem formulation."""


class SimplexException(Exception):
    """Exception raised during simplex execution or solution lookup."""


class SolutionNotAvailableException(SimplexException):
    """Raised when requesting a primal or dual solution that is not available."""

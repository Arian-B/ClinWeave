"""Standardized service errors."""


class ServiceError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 502) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class DownstreamServiceError(ServiceError):
    def __init__(self, service: str, detail: str) -> None:
        super().__init__("DOWNSTREAM_SERVICE_ERROR", f"{service}: {detail}", 502)


class DownstreamTimeoutError(ServiceError):
    def __init__(self, service: str) -> None:
        super().__init__("DOWNSTREAM_TIMEOUT", f"Timed out calling {service}", 504)

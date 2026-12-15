"""FastAPI routers for settings, jobs, projects, exports, and system health."""

from app.api.routes_exports import router as exports_router
from app.api.routes_jobs import router as jobs_router
from app.api.routes_projects import router as projects_router
from app.api.routes_settings import router as settings_router
from app.api.routes_system import router as system_router

__all__ = [
    "exports_router",
    "jobs_router",
    "projects_router",
    "settings_router",
    "system_router",
]

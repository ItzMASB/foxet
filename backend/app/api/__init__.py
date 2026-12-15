"""FastAPI routers for settings, jobs, projects, and schema contract."""

from app.api.routes_jobs import router as jobs_router
from app.api.routes_projects import router as projects_router
from app.api.routes_settings import router as settings_router

__all__ = ["jobs_router", "projects_router", "settings_router"]

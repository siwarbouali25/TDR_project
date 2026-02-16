from django.urls import path
from .views import projects_search, metadata_filters, agent_search

urlpatterns = [
    # path("search", search_simple, name="search"),
    path("projects_search", projects_search, name="projects_search"),
    path("metadata/filters/", metadata_filters, name="metadata_filters"),
    path("agent/search/", agent_search, name="agent_search"),


        
    
]
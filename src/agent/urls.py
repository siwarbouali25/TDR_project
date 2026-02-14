from django.urls import path
from .views import search_simple, test

urlpatterns = [
    path("search", search_simple, name="search"),
    path("test", test, name="test")
        
    
]
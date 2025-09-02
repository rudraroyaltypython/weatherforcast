from django.urls import path
from .views import forecast_weather

urlpatterns = [
    path('', forecast_weather, name='forecast_weather'),
]

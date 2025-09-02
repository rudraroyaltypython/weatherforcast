from django.db import models

class WeatherData(models.Model):
    date = models.DateField()
    latitude = models.FloatField()
    longitude = models.FloatField()
    temp = models.FloatField()
    rain = models.FloatField()
    wind = models.FloatField()

    class Meta:
        unique_together = ('date', 'latitude', 'longitude')

    def __str__(self):
        return f"{self.date} - ({self.latitude},{self.longitude})"

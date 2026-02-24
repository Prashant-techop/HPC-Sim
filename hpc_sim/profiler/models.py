from django.db import models

class BenchmarkRun(models.Model):
    # The name of the AI model (e.g., "ResNet50", "BERT")
    model_name = models.CharField(max_length=100)

    # Was this run using OpenVINO? (True/False)
    is_optimized = models.BooleanField(default=False)

    # Performance Metrics
    inference_time_ms = models.FloatField(help_text="Time taken for one pass in milliseconds")
    cpu_usage_percent = models.FloatField(help_text="Average CPU usage during run")
    ram_usage_mb = models.FloatField(help_text="Peak RAM usage in MB")

    # When did this run happen?
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.model_name} - {self.inference_time_ms}ms"
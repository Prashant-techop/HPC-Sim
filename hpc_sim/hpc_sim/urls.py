from django.contrib import admin
from django.urls import path
from profiler import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.dashboard, name='dashboard'),  # Homepage
    path('run-test/', views.run_benchmark, name='run_test'),  # The API button
]
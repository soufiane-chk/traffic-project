from django.urls import path
from solver_app import views

urlpatterns = [
    path('', views.index, name='index'),
    path('solve/', views.solve_problem, name='solve'),
]

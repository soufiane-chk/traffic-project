from django import forms


class LPProblemForm(forms.Form):
    """Form for inputting a Linear Programming problem"""
    
    problem_name = forms.CharField(
        max_length=100,
        initial="My LP Problem",
        widget=forms.TextInput(attrs={'class': 'form-control'})
    )
    
    objective_type = forms.ChoiceField(
        choices=[('max', 'Maximize'), ('min', 'Minimize')],
        widget=forms.RadioSelect(attrs={'class': 'form-check-input'})
    )
    
    num_variables = forms.IntegerField(
        min_value=2,
        max_value=4,
        initial=2,
        widget=forms.Select(
            choices=[(2, '2 variables'), (3, '3 variables'), (4, '4 variables')],
            attrs={'class': 'form-control', 'onchange': 'updateVariables()'}
        )
    )
    
    num_constraints = forms.IntegerField(
        min_value=1,
        max_value=10,
        initial=2,
        widget=forms.TextInput(attrs={'class': 'form-control', 'type': 'number'})
    )
    
    # Objective coefficients (dynamic, will be filled by JS)
    objective_coeff_1 = forms.FloatField(widget=forms.HiddenInput())
    objective_coeff_2 = forms.FloatField(widget=forms.HiddenInput())
    objective_coeff_3 = forms.FloatField(required=False, widget=forms.HiddenInput())
    objective_coeff_4 = forms.FloatField(required=False, widget=forms.HiddenInput())
    
    # Constraints data (JSON format)
    constraints_data = forms.CharField(
        widget=forms.Textarea(attrs={'style': 'display:none;'})
    )

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import time
import random

# Define Fuzzy variables
temperature= ctrl.Antecedent(np.arange(0,41,1), 'temperature')
humidity= ctrl.Antecedent(np.arange(0,101,1), 'humidity')
comfort= ctrl.Consequent(np.arange(0,11,1), 'comfort')

# Define Membership Functions

temperature['cold']= fuzz.trimf(temperature.universe, [0,0,20])
temperature['warm']= fuzz.trimf(temperature.universe, [15,25,35])
temperature['hot']= fuzz.trimf(temperature.universe, [30,40,40])

humidity['dry']= fuzz.trimf(humidity.universe, [0,0,10])
humidity['normal']= fuzz.trimf(humidity.universe, [20,45,70])
humidity['high']= fuzz.trimf(humidity.universe, [60,100,100])

comfort['low']= fuzz.trimf(comfort.universe, [0,0,3])
comfort['medium']= fuzz.trimf(comfort.universe, [3,5,7])
comfort['high']= fuzz.trimf(comfort.universe, [6,10,10])

# Defien Rules
rules=[
    ctrl.Rule(temperature['cold'] & humidity['dry'], comfort['low']),
    ctrl.Rule(temperature['cold'] & humidity['normal'], comfort['medium']),
    ctrl.Rule(temperature['cold']& humidity['high'], comfort['low']),
    ctrl.Rule(temperature['warm'] & humidity['normal'], comfort['high']),
    ctrl.Rule(temperature['warm']& humidity['high'], comfort['medium']),
    ctrl.Rule(temperature['warm'] & humidity['dry'], comfort['high']),
    ctrl.Rule(temperature['hot'] & humidity['normal'], comfort['medium']),
    ctrl.Rule(temperature['hot'] & humidity['dry'], comfort['low']),
    ctrl.Rule(temperature['hot'] & humidity['high'], comfort['low'])

]

comfort_ctrl= ctrl.ControlSystem(rules)
comfort_simulation= ctrl.ControlSystemSimulation(comfort_ctrl)

print("Real-Time Fuzzy Comfort Classification (press Ctrl+C to stop):")

try:
    while True:
        temp_input= random.uniform(10,30)
        humid_input= random.uniform(20,90)
        if 0 <= temp_input <= 40 and 0 <= humid_input <= 100:
            comfort_simulation.input['temperature']= temp_input
            comfort_simulation.input['humidity']= humid_input
            comfort_simulation.compute()

            if 'comfort' in comfort_simulation.output:
                result= comfort_simulation.output['comfort']
                print(f"Temp: {temp_input:.2f}, Humidity: {humid_input:.2f} Comfort: {result:.2f}")
            else:
                 print(f"Computation failed for Temp: {temp_input:.2f}°C, Humidity: {humid_input:.2f}%")
        else:
             print(f"Input out of range → Temp: {temp_input:.2f}, Humidity: {humid_input:.2f}")
        
        time.sleep(1)
except KeyboardInterrupt:
    print('Stopped')

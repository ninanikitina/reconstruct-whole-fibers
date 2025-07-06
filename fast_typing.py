import pyautogui
import time

# Your code snippet to "type"
code = """
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 10, 100)
y = np.sin(x)

plt.plot(x, y)
plt.show()
"""

# Small delay before typing (so you can click into PyCharm)
time.sleep(3)

for char in code:
    pyautogui.write(char)
    time.sleep(0.02)  # Adjust speed for effect (lower = faster)
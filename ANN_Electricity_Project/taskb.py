# ================================
# IMPORT LIBRARIES
# ================================
import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz

# ================================
# FUNCTION TO SHOW + SAVE
# ================================
def show_and_save(filename):
    plt.savefig(filename)
    plt.show(block=False)
    plt.pause(2)
    plt.close()

# ================================
# 1. BLOOD PRESSURE
# ================================
bp = np.arange(0, 181, 1)

bp_low = fuzz.trimf(bp, [0, 0, 90])
bp_normal = fuzz.trimf(bp, [80, 100, 120])
bp_high = fuzz.trimf(bp, [110, 180, 180])

plt.figure()
plt.plot(bp, bp_low, label='Low')
plt.plot(bp, bp_normal, label='Normal')
plt.plot(bp, bp_high, label='High')
plt.title("Blood Pressure Membership Function")
plt.xlabel("Blood Pressure")
plt.ylabel("Membership Degree")
plt.legend()
show_and_save("bp_membership.png")


# ================================
# 2. CHOLESTEROL
# ================================
chol = np.arange(0, 301, 1)

chol_low = fuzz.trimf(chol, [0, 0, 180])
chol_medium = fuzz.trimf(chol, [150, 200, 240])
chol_high = fuzz.trimf(chol, [200, 300, 300])

plt.figure()
plt.plot(chol, chol_low, label='Low')
plt.plot(chol, chol_medium, label='Medium')
plt.plot(chol, chol_high, label='High')
plt.title("Cholesterol Membership Function")
plt.xlabel("Cholesterol")
plt.ylabel("Membership Degree")
plt.legend()
show_and_save("chol_membership.png")


# ================================
# 3. EXERCISE
# ================================
ex = np.arange(0, 11, 1)

ex_poor = fuzz.trimf(ex, [0, 0, 3])
ex_moderate = fuzz.trimf(ex, [2, 5, 6])
ex_good = fuzz.trimf(ex, [5, 10, 10])

plt.figure()
plt.plot(ex, ex_poor, label='Poor')
plt.plot(ex, ex_moderate, label='Moderate')
plt.plot(ex, ex_good, label='Good')
plt.title("Exercise Membership Function")
plt.xlabel("Exercise Level")
plt.ylabel("Membership Degree")
plt.legend()
show_and_save("exercise_membership.png")


print("✅ All graphs generated successfully!")
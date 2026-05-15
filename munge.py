import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

returns = pd.DataFrame(np.random.normal(1.0, 0.03, (100)))
prices = returns.cumprod()

prices.plot()
plt.title('Randomly-Generated Prices')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend(loc=0)

print(prices)

print(prices.describe())
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Create epochs (1 to 10)
epochs = np.arange(1, 11)

# Step 2: Generate synthetic training loss values
# We'll simulate a decreasing loss curve
np.random.seed(42)  # for reproducibility
training_loss = np.linspace(0.9, 0.3, 10) + np.random.normal(0, 0.02, 10)

# Step 3: Line Plot (Loss vs Epoch)
plt.figure(figsize=(8, 5))
plt.plot(epochs, training_loss, marker='o', linestyle='-', color='b')
plt.title("Training Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

# Step 4: Scatter Plot (Epoch vs Loss)
plt.figure(figsize=(8, 5))
plt.scatter(epochs, training_loss, color='r')
plt.title("Scatter Plot of Loss vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

# Step 5: Bar Chart (Model Accuracy Comparison)
models = ["Model A", "Model B", "Model C"]
accuracy = [0.85, 0.90, 0.88]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracy, color=['green', 'blue', 'orange'])
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.ylim(0.8, 1.0)  # zoom in for clarity
plt.show()

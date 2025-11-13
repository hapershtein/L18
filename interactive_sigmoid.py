import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

class SigmoidPlotter:
    def __init__(self, initial_beta0=0.0, initial_beta1=1.0):
        """
        Initializes the interactive plot for the generalized sigmoid function.
        """
        self.fig, self.ax = plt.subplots(figsize=(10, 7))
        plt.subplots_adjust(left=0.1, bottom=0.3)

        self.z = np.linspace(-10, 10, 400)

        # Create and position the sliders
        ax_beta0 = plt.axes([0.15, 0.15, 0.65, 0.03])
        ax_beta1 = plt.axes([0.15, 0.1, 0.65, 0.03])

        # Note: The slider objects must be stored as instance attributes (e.g., self.beta0_slider)
        # to prevent them from being garbage-collected, which would cause the UI to fail.
        self.beta0_slider = Slider(
            ax=ax_beta0,
            label='$\\beta_0$ (Shift)',
            valmin=-5.0,
            valmax=5.0,
            valinit=initial_beta0
        )

        self.beta1_slider = Slider(
            ax=ax_beta1,
            label='$\\beta_1$ (Steepness)',
            valmin=-5.0,
            valmax=5.0,
            valinit=initial_beta1
        )

        # Register the update function to be called on slider value change
        self.beta0_slider.on_changed(self.update)
        self.beta1_slider.on_changed(self.update)

        # --- Initial Plot Setup ---
        # The plot line must also be an instance attribute to be accessible in the update method.
        self.line, = self.ax.plot(self.z, self.generalized_sigmoid(self.z, initial_beta0, initial_beta1), lw=2, color='blue')
        self.ax.set_xlabel('z')
        self.ax.set_ylabel('s(z)')
        self.ax.grid(True)
        self.ax.set_ylim(-0.1, 1.1)
        
        # Set the initial title
        self.update(None)

    def generalized_sigmoid(self, z, beta0, beta1):
        """
        Calculates the generalized logistic sigmoid function.
        s(z) = 1 / (1 + e^-(beta0 + beta1*z))
        """
        exponent = -(beta0 + beta1 * z)
        return 1 / (1 + np.exp(exponent))

    def update(self, val):
        """This function is called whenever a slider's value is changed."""
        # Get current slider values
        beta0 = self.beta0_slider.val
        beta1 = self.beta1_slider.val
        
        # Recalculate y-data and update the plot line
        new_y = self.generalized_sigmoid(self.z, beta0, beta1)
        self.line.set_ydata(new_y)
        
        # Update the title to show the current formula
        self.ax.set_title(f'$s(z) = 1 / (1 + e^{{-({beta0:.2f} + {beta1:.2f}z)}}$)')
        
        # Redraw the plot canvas
        self.fig.canvas.draw_idle()

    def show(self):
        """Display the plot."""
        plt.show()

if __name__ == '__main__':
    # Create an instance of the plotter and display it.
    # The 'plotter' variable holds the instance, ensuring it's not garbage-collected.
    plotter = SigmoidPlotter(initial_beta0=0.0, initial_beta1=1.0)
    plotter.show()

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider

class LogisticSurfacePlotter:
    """
    A class to create an interactive 3D surface plot of the logistic function.
    This visualization shows p(x) as a function of beta0 and beta1.
    A slider for `x` controls the surface shape.
    Sliders for `beta0` and `beta1` control a highlighted point on the surface.
    """
    def __init__(self, initial_x=1.0, initial_b0=0.0, initial_b1=0.0):
        """
        Initializes the plot, sliders, and data.
        """
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        # Make more room at the bottom for three sliders
        plt.subplots_adjust(left=0.1, bottom=0.3)

        # --- Data Grid for the surface ---
        beta0_range = np.arange(-10, 10, 0.5)
        beta1_range = np.arange(-10, 10, 0.5)
        self.B0_grid, self.B1_grid = np.meshgrid(beta0_range, beta1_range)

        # --- Sliders ---
        ax_x = plt.axes([0.2, 0.15, 0.65, 0.03])
        ax_b0 = plt.axes([0.2, 0.1, 0.65, 0.03])
        ax_b1 = plt.axes([0.2, 0.05, 0.65, 0.03])

        self.x_slider = Slider(ax=ax_x, label='$x$ value', valmin=-10.0, valmax=10.0, valinit=initial_x, valstep=0.1)
        self.b0_slider = Slider(ax=ax_b0, label='$\\beta_0$ point', valmin=-10.0, valmax=10.0, valinit=initial_b0, valstep=0.1)
        self.b1_slider = Slider(ax=ax_b1, label='$\\beta_1$ point', valmin=-10.0, valmax=10.0, valinit=initial_b1, valstep=0.1)

        self.x_slider.on_changed(self.update)
        self.b0_slider.on_changed(self.update)
        self.b1_slider.on_changed(self.update)
        
        # --- Plot Objects ---
        self.surface = None
        self.point = None
        self.last_x = initial_x

    def sigmoid(self, z):
        """The standard logistic sigmoid function."""
        return 1 / (1 + np.exp(-z))

    def update(self, val):
        """
        This function is called whenever any slider value changes.
        """
        x = self.x_slider.val
        b0 = self.b0_slider.val
        b1 = self.b1_slider.val
        
        # --- Update the Surface ---
        # Only redraw the full surface if the `x` value has changed, for efficiency.
        if x != self.last_x or self.surface is None:
            if self.surface:
                self.surface.remove()
            P_grid = self.sigmoid(self.B0_grid + self.B1_grid * x)
            self.surface = self.ax.plot_surface(self.B0_grid, self.B1_grid, P_grid, cmap='viridis', alpha=0.6, edgecolor='none', zorder=0)
            self.last_x = x

        # --- Update the Point ---
        if self.point:
            self.point.remove()
        p_point = self.sigmoid(b0 + b1 * x)
        self.point = self.ax.scatter([b0], [b1], [p_point], color='red', s=100, depthshade=True, zorder=10, label='Current Point')
        
        # --- Set Labels and Title ---
        self.ax.set_xlabel('$\\beta_0$ (Intercept)')
        self.ax.set_ylabel('$\\beta_1$ (Slope)')
        self.ax.set_zlabel('$p(x)$ (Probability)')
        self.ax.set_title(f'Logistic Regression Surface for $x = {x:.2f}$')
        
        self.ax.set_xlim([-10, 10])
        self.ax.set_ylim([-10, 10])
        self.ax.set_zlim([0, 1])
        
        self.fig.canvas.draw_idle()

    def show(self):
        """Performs the initial plot and shows the window."""
        self.update(None)
        plt.show()

if __name__ == '__main__':
    plotter = LogisticSurfacePlotter(initial_x=1.0, initial_b0=0.0, initial_b1=1.0)
    plotter.show()

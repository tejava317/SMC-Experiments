import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA


def set_seed(seed):
    np.random.seed(seed)

def visualize_dataset_2d(dataset, desc: str, save_path: str | None = None):
    """
    Visualize the dataset in a 2D projection.
    Uses PCA for dimensionality reduction when data has more than 2 dimensions.
    Includes scatter plot and density contour lines.

    Args:
        dataset: Dataset object containing samples
        desc: Description of the dataset
        save_path: Path to save the figure
    """
    samples = dataset.get_samples()
    n_dims = samples.shape[1]
    
    # # Apply PCA if data has more than 2 dimensions
    # if n_dims > 2:
    #     pca = PCA(n_components=2)
    #     samples_2d = pca.fit_transform(samples)
    #     x = samples_2d[:, 0]
    #     y = samples_2d[:, 1]
    #     explained_variance = pca.explained_variance_ratio_
    #     use_pca = True
    # else:
    #     x = samples[:, 0]
    #     y = samples[:, 1]
    #     use_pca = False
    x = samples[:, 0]
    y = samples[:, 1]
    use_pca = False
    
    # Create grid for contour plot
    x_min, x_max = x.min() - 10, x.max() + 10
    y_min, y_max = y.min() - 10, y.max() + 10
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )
    
    # Compute KDE for density estimation
    positions = np.vstack([xx.ravel(), yy.ravel()])
    kde = gaussian_kde(np.vstack([x, y]))
    density = kde(positions).reshape(xx.shape)
    
    # Set colors based on desc
    if desc == 'Pretrained Distribution':  # Pretrained Distribution or others
        contour_color = 'darkblue'
        scatter_color = 'navy'
    elif desc == "Reward-Tilted Distribution":
        contour_color = 'orangered'
        scatter_color = 'tomato'
    # elif desc == 'SMC Distribution':
    else:
        contour_color = 'darkolivegreen'
        scatter_color = 'darkgreen'
    # else:
    #     raise ValueError(f'Invalid description: {desc}')
    
    # Plot
    plt.figure(figsize=(10, 8))
    
    # Contour lines
    plt.contour(xx, yy, density, levels=10, colors=contour_color, linewidths=0.5)
    
    # Scatter plot
    plt.scatter(x, y, alpha=0.4, s=8, c=scatter_color, edgecolors='none')
    
    # if use_pca:
    #     plt.xlabel(f'PC1 ({explained_variance[0]:.1%} variance)')
    #     plt.ylabel(f'PC2 ({explained_variance[1]:.1%} variance)')
    #     plt.title(f'{desc} 2D Projection (PCA)')
    # else:
    #     plt.xlabel('Dimension 1')
    #     plt.ylabel('Dimension 2')
    #     plt.title(f'{desc} 2D Projection')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.title(f'{desc} 2D Projection')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()

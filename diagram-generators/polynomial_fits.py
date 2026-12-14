"""Render the Week 7 example on one common synthetic sample and axis scale."""
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial

output = Path(__file__).resolve().parents[1] / 'figures/lecture-hall/polynomial-fits.svg'


def generate():
    x = np.sort(np.cos(np.arange(16) * np.pi / 15))
    noise = np.array([.06, -.14, .15, -.08, .11, -.12, .08, .13,
                      -.10, .13, -.14, .15, -.07, .10, -.16, .08])
    y = .6 * x - 1.25 * x**3 + noise
    grid = np.linspace(-1, 1, 145)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="386" viewBox="0 0 1120 386">',
        '<title>Least-squares fits on the same sixteen synthetic observations</title>',
        '<g font-family="Arial,sans-serif" fill="#112e43" text-anchor="middle">',
    ]
    for i, degree in enumerate((1, 3, 15)):
        fit = Polynomial.fit(x, y, degree)
        if degree == 15:
            np.testing.assert_allclose(fit(x), y, atol=1e-8)
        assert np.max(abs(fit(grid))) < .95
        svg.append(f'<g transform="translate({i * 378 + 12} 0)">')
        svg.append(f'<text x="170" y="34" font-size="28" font-weight="700">Degree {degree}</text>')
        svg.append('<rect x="0" y="53" width="340" height="261" rx="6" fill="#eef4f7"/>')
        svg.append('<path d="M0 184H340 M170 53V314" stroke="#b0c6d0" stroke-width="1.5"/>')
        points = ' '.join(f'{170+155*u:.1f},{184-130*v:.1f}' for u, v in zip(grid, fit(grid)))
        svg.append(f'<polyline points="{points}" stroke="#08695c" stroke-width="4" fill="none"/>')
        for u, v in zip(x, y):
            svg.append(f'<circle cx="{170+155*u:.1f}" cy="{184-130*v:.1f}" r="5.7" fill="#974507" stroke="white" stroke-width="1.4"/>')
        rmse = np.sqrt(np.mean((fit(x) - y)**2))
        svg.append(f'<text x="170" y="361" font-size="24">Training RMSE  {rmse:.3f}</text></g>')
    output.write_text('\n'.join([*svg, '</g></svg>', '']), encoding='utf-8')


if __name__ == '__main__':
    generate()

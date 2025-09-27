import argparse, os, pandas as pd, yaml
from roulette_pkg.io_ops import read_img, save_img
from roulette_pkg.preprocess import rgb_to_gray, image_blur, equalize_adapthist
from roulette_pkg.center import estimate_center
from roulette_pkg.edges import canny_edges, sobel_gradients, radial_gradient_mask
from roulette_pkg.components import morph_link, connected_arc_components
from roulette_pkg.fits import fit_circles_for_components, group_by_radius, refine_ellipses_from_groups
from roulette_pkg.viz import overlay_edges, overlay_circles, overlay_ellipses

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override config with command line arguments if provided
    for key, value in vars(args).items():
        if key in config and value is not None:
            config[key] = value

    # Convert canny to a list
    config['canny'] = [config['canny']['low'], config['canny']['high']]

    os.makedirs(args.outdir, exist_ok=True)

    # ---- 1) IO + grayscale + blur (easy to swap) ----
    img_orig = read_img(args.image)
    img_gray = rgb_to_gray(img_orig)
    if config['clahe'] and config['clahe']>0:
        img_gray = equalize_adapthist(img_gray, clip=config['clahe'])
    img_blur = image_blur(img_gray, method=config['blur'], ksize=5, sigma=0) if config['blur']!="none" else img_gray
    save_img(os.path.join(args.outdir, "01_gray.png"), img_gray)

    # ---- 2) Center + edges + radial mask ----
    cx, cy = estimate_center(img_blur)
    edges = canny_edges(img_blur, low=config['canny'][0], high=config['canny'][1], blur=False)
    gx, gy, mag = sobel_gradients(img_blur)
    radial = radial_gradient_mask(edges, gx, gy, (cx,cy), cos_thresh=config['cos'], rmin_frac=0.12, rmax_frac=0.95)
    radial = morph_link(radial, 3, 1)
    save_img(os.path.join(args.outdir, "02_edges.png"), edges)
    save_img(os.path.join(args.outdir, "03_radial_mask.png"), radial)
    save_img(os.path.join(args.outdir, "03_overlay.png"), overlay_edges(img_orig, radial))

    # ---- 3) Components → Pratt/Taubin circles → Fitzgibbon ellipses ----
    labels, selected, comp_pts = connected_arc_components(radial, (cx,cy), config['minpix'], config['minspan'])
    circles = fit_circles_for_components(selected, comp_pts, (cx,cy), img_orig.shape[:2])
    save_img(os.path.join(args.outdir, "04_circles.png"), overlay_circles(img_orig, circles, (cx,cy)))

    groups = group_by_radius(circles, tol_px=14.0)
    ell = refine_ellipses_from_groups(groups, circles, comp_pts)
    save_img(os.path.join(args.outdir, "05_ellipses.png"), overlay_ellipses(img_orig, ell, (cx,cy)))

    pd.DataFrame(ell).to_csv(os.path.join(args.outdir, "rings_params.csv"), index=False)
    print("Done. Output dir:", args.outdir)

if __name__ == "__main__":
    main()

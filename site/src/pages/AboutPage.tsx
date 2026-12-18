const REPO = "https://github.com/pearsonkyle/Mars-Brain-Coral-Network";

export function AboutPage() {
  return (
    <article className="about">
      <h1>How this works</h1>
      <p className="lede">
        Brain coral terrain is a patterned ground on Mars, a few metres across per cell, that forms where ice sits close to
        the surface. This project searched the HiRISE archive for it with a two-stage neural network. <a href="#/story">The story</a> sets what it found against climate and frost heave models. The later analyses and this site were written with an AI assistant after the project's funding ended; <a href="#/story">the story's last section</a> says how.
      </p>
      <section>
        <h2>The search</h2>
        <ol>
          <li>
            <strong>Classifier.</strong> Each HiRISE RED image is decoded at about 1 m/px and cut into 128 × 128 tiles. A
            MobileNetV3 classifier labels each tile brain coral or background (98.6% of brain coral tiles and 99.0% of
            background tiles correct on held-out data).
          </li>
          <li>
            <strong>Segmentation.</strong> Images with flagged tiles are segmented at full resolution with a U-Net to measure
            the area covered.
          </li>
          <li>
            <strong>Review.</strong> People checked a sample of flagged images. Their notes are on the map.
          </li>
        </ol>
      </section>
      <section>
        <h2>The classifier in your browser</h2>
        <p>
          The Classify page runs the same model with ONNX Runtime Web. HiRISE images are single-tile JPEG 2000 files of
          up to a few GB, so the page reads the codestream's packet table and loads only the packets for 1 m/px (about
          8% of the file), rebuilds a small codestream and decodes it with OpenJPEG compiled to WebAssembly. The result is
          the same, pixel for pixel, as decoding the whole file. Nothing leaves your computer.
        </p>
        <p>
          HiRISE's server only allows browser downloads from NASA's own site (CORS), so this page can't fetch images for
          you: download the <code>_RED.JP2</code> (and its <code>.LBL</code>) from the links on the map or Classify page,
          then open them here.
        </p>
      </section>
      <section>
        <h2>Data and credits</h2>
        <ul>
          <li>Images: HiRISE, NASA/JPL/University of Arizona, via the PDS.</li>
          <li>Basemap: MGS MOLA colour shaded relief (USGS Astrogeology).</li>
          <li>
            Code, weights and paper: <a href={REPO}>{REPO.replace("https://", "")}</a>.
          </li>
        </ul>
      </section>
    </article>
  );
}

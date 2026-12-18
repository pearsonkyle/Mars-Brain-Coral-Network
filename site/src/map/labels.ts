/** Graticule labels in the HiRISE convention: latitude N/S, longitude 0–360°E. */
export const latLabel = (lat: number): string => (lat === 0 ? "0°" : `${Math.abs(lat)}°${lat > 0 ? "N" : "S"}`);
export const lonLabel = (lon: number): string => `${((lon % 360) + 360) % 360}°E`;

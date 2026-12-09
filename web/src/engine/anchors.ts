import rawAnchors from '../../../schema/anchors.json';
import { CambiumGenome, FriendlyGenomeInput, makeGenome } from './genome';

export interface GoldenAnchor {
  id: string;
  name: string;
  prompt: string;
  tagline: string;
  genome: CambiumGenome;
}

interface RawAnchor {
  id: string;
  name: string;
  prompt: string;
  tagline: string;
  genome: FriendlyGenomeInput;
}

/**
 * 12 hand-crafted Golden Anchors loaded from the shared schema/anchors.json
 * single source of truth (used identically by web preview and ML calibration).
 */
export const GOLDEN_ANCHORS: GoldenAnchor[] = (rawAnchors as RawAnchor[]).map((a) => ({
  id: a.id,
  name: a.name,
  prompt: a.prompt,
  tagline: a.tagline,
  genome: makeGenome(a.genome),
}));

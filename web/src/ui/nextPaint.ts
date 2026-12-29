/** Resolves once pending DOM changes have been painted. (`withResolvers` is not in our ES2022 lib.) */
export const nextPaint = () =>
  new Promise<void>((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));

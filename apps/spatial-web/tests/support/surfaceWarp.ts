import { type Page } from '@playwright/test'

// The warp actually on the root, read back as numbers so serialisation cannot make a
// wrong matrix look right or a right one look wrong. Null when there is no matrix3d.
//
// Inline style, not computed: a warp that happens to be affine computes to `matrix(...)`,
// and a reader that insisted on `matrix3d` would then report "no warp" for a warp that is
// on the element. Two spec files read it, so it lives here rather than in either.
export async function rootWarp(page: Page): Promise<number[] | null> {
  return page.locator('#surface-root').evaluate((node) => {
    const match = /^matrix3d\((.*)\)$/.exec((node as HTMLElement).style.transform)
    if (match === null) return null
    return match[1].split(',').map((entry) => Number(entry))
  })
}

import React, { useEffect, useRef, useState } from "react";

export interface ViewTransform {
  scale: number;
  tx: number;
  ty: number;
}

const MIN_SCALE = 0.25;
const MAX_SCALE = 8;

/** Shared zoom/pan state. Pass the same instance to several ZoomPanes to
 *  keep their viewports synchronized (side-by-side review).
 *
 *  Fit is computed for the pane it is given, never replayed: panes differ in
 *  size between modes (side-by-side is a third of overlay) and with the
 *  window. While the view is still fitted (no zoom, pan, navigation or 100%
 *  since), callers refit it when the pane changes. */
export function useViewTransform() {
  const [transform, setTransform] = useState<ViewTransform>({ scale: 1, tx: 0, ty: 0 });
  const content = useRef<{ width: number; height: number } | null>(null);
  const fitted = useRef(false);
  // a fitted tall page can be below MIN_SCALE; zooming out must not jump to it
  const minScale = useRef(MIN_SCALE);

  const zoomAt = (cx: number, cy: number, factor: number) => {
    fitted.current = false;
    setTransform((prev) => {
      const scale = Math.min(MAX_SCALE, Math.max(minScale.current, prev.scale * factor));
      const k = scale / prev.scale;
      return { scale, tx: cx - (cx - prev.tx) * k, ty: cy - (cy - prev.ty) * k };
    });
  };

  const panBy = (dx: number, dy: number) => {
    fitted.current = false;
    setTransform((prev) => ({ ...prev, tx: prev.tx + dx, ty: prev.ty + dy }));
  };

  /** Grow the remembered content size to cover an image of this natural
   *  size (reference and candidate can differ). True when it changed. */
  const includeContent = (width: number, height: number) => {
    const current = content.current;
    if (current && width <= current.width && height <= current.height) return false;
    content.current = {
      width: Math.max(width, current?.width ?? 0),
      height: Math.max(height, current?.height ?? 0),
    };
    return true;
  };

  /** Forget the content and the fit (a different page is shown). */
  const clear = () => {
    content.current = null;
    fitted.current = false;
    minScale.current = MIN_SCALE;
  };

  const hasContent = () => content.current !== null;

  /** Fit the content into a pane of the given inner size, centered. */
  const fit = (paneWidth: number, paneHeight: number) => {
    const size = content.current;
    if (!size || paneWidth <= 0 || paneHeight <= 0) return;
    const scale = Math.min(paneWidth / size.width, paneHeight / size.height, 1);
    minScale.current = Math.min(MIN_SCALE, scale);
    fitted.current = true;
    setTransform({
      scale,
      tx: (paneWidth - size.width * scale) / 2,
      ty: (paneHeight - size.height * scale) / 2,
    });
  };

  /** Refit for a changed pane, unless the reviewer moved the view since. */
  const refitIfFitted = (paneWidth: number, paneHeight: number) => {
    if (fitted.current) fit(paneWidth, paneHeight);
  };

  const actualSize = () => {
    fitted.current = false;
    setTransform({ scale: 1, tx: 0, ty: 0 });
  };

  /** Center the viewport on a point given in image coordinates. */
  const centerOn = (x: number, y: number, viewportWidth: number, viewportHeight: number) => {
    fitted.current = false;
    setTransform((prev) => ({
      ...prev,
      tx: viewportWidth / 2 - x * prev.scale,
      ty: viewportHeight / 2 - y * prev.scale,
    }));
  };

  return {
    transform, zoomAt, panBy, centerOn, actualSize,
    includeContent, clear, hasContent, fit, refitIfFitted,
  };
}

/** Inner size of a zoom pane (inside its border), where content is placed. */
export function paneSize(pane: Element | null | undefined): { width: number; height: number } | null {
  if (!pane) return null;
  const element = pane as HTMLElement;
  return { width: element.clientWidth, height: element.clientHeight };
}

/** Fit `view` to the first visible pane under `root` when an image loads,
 *  and refit it while still fitted when that pane is resized. */
export function useFitToPane(
  view: ViewTransformApi,
  root: React.RefObject<HTMLElement | null>,
  key: unknown,
) {
  // a different page: forget the old size and fit again on its first load
  // (during render, so the new image's ref callback sees the cleared state)
  const shownKey = useRef(key);
  if (shownKey.current !== key) {
    shownKey.current = key;
    view.clear();
  }

  const primaryPane = () => {
    const panes = root.current?.querySelectorAll<HTMLElement>(".zoom-pane") ?? [];
    return Array.from(panes).find((pane) => pane.clientWidth > 0 && pane.clientHeight > 0) ?? null;
  };

  // every image of the page reports its size: the fit covers the largest
  // (a candidate of another size must not overflow its pane)
  const onImage = (img: HTMLImageElement | null) => {
    if (!img || !img.complete || !img.naturalWidth) return;
    const first = !view.hasContent();
    if (!view.includeContent(img.naturalWidth, img.naturalHeight)) return;
    const size = paneSize(primaryPane());
    if (!size) return;
    if (first) view.fit(size.width, size.height);
    else view.refitIfFitted(size.width, size.height);
  };

  const fitNow = () => {
    const size = paneSize(primaryPane());
    if (size) view.fit(size.width, size.height);
  };

  const refit = () => {
    const size = paneSize(primaryPane());
    if (size) view.refitIfFitted(size.width, size.height);
  };

  // pane resizes (window, layout) refit a fitted view; one observed pane,
  // ignoring sub-pixel jitter and the 0x0 rects of an unmounting mode
  useEffect(() => {
    const element = root.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    let last = { width: 0, height: 0 };
    const observer = new ResizeObserver(() => {
      const size = paneSize(primaryPane());
      if (!size || size.width === 0 || size.height === 0) return;
      if (Math.abs(size.width - last.width) < 1 && Math.abs(size.height - last.height) < 1) return;
      last = size;
      view.refitIfFitted(size.width, size.height);
    });
    observer.observe(element);
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return {
    imageProps: {
      ref: onImage,
      onLoad: (e: React.SyntheticEvent<HTMLImageElement>) => onImage(e.currentTarget),
    },
    fitNow,
    refit,
  };
}

export type ViewTransformApi = ReturnType<typeof useViewTransform>;

export function ZoomPane({
  view,
  children,
  testid,
  height = "62vh",
}: {
  view: ViewTransformApi;
  children: React.ReactNode;
  testid?: string;
  height?: string;
}) {
  const paneRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);

  // React registers wheel listeners passively; zooming must preventDefault
  // to stop the page from scrolling, so attach natively.
  useEffect(() => {
    const pane = paneRef.current;
    if (!pane) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = pane.getBoundingClientRect();
      const factor = event.deltaY < 0 ? 1.2 : 1 / 1.2;
      view.zoomAt(event.clientX - rect.left, event.clientY - rect.top, factor);
    };
    pane.addEventListener("wheel", onWheel, { passive: false });
    return () => pane.removeEventListener("wheel", onWheel);
  }, [view]);

  return (
    <div
      ref={paneRef}
      className="zoom-pane"
      data-testid={testid}
      data-zoom={view.transform.scale.toFixed(2)}
      style={{ height }}
      onDoubleClick={() => {
        const size = paneSize(paneRef.current);
        if (size) view.fit(size.width, size.height);
      }}
      onMouseDown={(event) => {
        drag.current = { x: event.clientX, y: event.clientY };
      }}
      onMouseMove={(event) => {
        if (!drag.current || event.buttons !== 1) return;
        view.panBy(event.clientX - drag.current.x, event.clientY - drag.current.y);
        drag.current = { x: event.clientX, y: event.clientY };
      }}
      onMouseUp={() => {
        drag.current = null;
      }}
      onMouseLeave={() => {
        drag.current = null;
      }}
    >
      <div
        className="zoom-content"
        style={{
          transform: `translate(${view.transform.tx}px, ${view.transform.ty}px) scale(${view.transform.scale})`,
          transformOrigin: "0 0",
        }}
      >
        {children}
      </div>
    </div>
  );
}

/**
 * Camera lifecycle for useSignRecognition, kept free of React and the DOM so it can be tested.
 *
 * Starting the camera waits for two things at once: the hand-tracking model and getUserMedia.
 * Two things can go wrong while it waits, and both used to leave the camera light on:
 *  - the page is left (or stop is pressed) before they resolve: the stream then arrives after
 *    cleanup already ran, so nothing ever stopped it;
 *  - the model fails to load while the camera opened fine: the stream was dropped unstopped.
 * Every start gets an id; stop (and every new start) makes older ids stale, and a stream that
 * arrives for a stale id, or alongside a failed model load, is stopped at once.
 */

export interface StoppableStream {
  getTracks(): { stop(): void }[];
}

export function stopStream(stream: StoppableStream): void {
  for (const track of stream.getTracks()) track.stop();
}

export class CameraSession<S extends StoppableStream = StoppableStream> {
  private generation = 0;
  private stream: S | null = null;

  /** Begin a new start attempt. Stops the current stream; earlier attempts become stale. */
  begin(): number {
    this.release();
    return ++this.generation;
  }

  isCurrent(id: number): boolean {
    return id === this.generation;
  }

  /** The stream of the current attempt, once it has been adopted. */
  get active(): S | null {
    return this.stream;
  }

  /** Keep a stream acquired for attempt `id`. A stale attempt's stream is stopped and refused. */
  adopt(id: number, stream: S): boolean {
    if (!this.isCurrent(id)) {
      stopStream(stream);
      return false;
    }
    this.stream = stream;
    return true;
  }

  /** Stop the camera and make any pending attempt stale (stop button, unmount). */
  end(): void {
    this.generation++;
    this.release();
  }

  private release(): void {
    if (this.stream) stopStream(this.stream);
    this.stream = null;
  }
}

/**
 * Load the model and open the camera for attempt `id`. Resolves to null if the attempt went stale
 * meanwhile (nothing to show, nothing left running). Throws the camera error first, then the model
 * error, so a denied permission is reported as such; the stream never outlives a failure.
 */
export async function openCamera<M, S extends StoppableStream>(
  session: CameraSession<S>,
  id: number,
  loadModel: () => Promise<M>,
  getStream: () => Promise<S>,
): Promise<{ model: M; stream: S } | null> {
  const [model, stream] = await Promise.allSettled([loadModel(), getStream()]);
  const stale = !session.isCurrent(id);
  if (stream.status === "fulfilled" && (stale || model.status === "rejected")) stopStream(stream.value);
  if (stale) return null;
  if (stream.status === "rejected") throw stream.reason;
  if (model.status === "rejected") throw model.reason;
  if (!session.adopt(id, stream.value)) return null;
  return { model: model.value, stream: stream.value };
}

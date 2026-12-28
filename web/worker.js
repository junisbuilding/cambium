// Static assets are served without running this; only requests that match no file get here.
// _headers marks whole paths immutable even on a 404, but is not applied to Worker responses.
export default {
  fetch() {
    return new Response('Not found', { status: 404, headers: { 'Cache-Control': 'no-store' } });
  },
};

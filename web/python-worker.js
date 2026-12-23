// Exécute le code Python de Jaris dans un bac à sable du navigateur (Pyodide) :
// il n'a aucun accès aux fichiers de l'ordinateur.
const RUN = `
import sys, io, traceback
def _jaris(code):
    out, err, old = io.StringIO(), '', (sys.stdout, sys.stderr)
    sys.stdout = sys.stderr = out
    try:
        exec(compile(code, 'programme.py', 'exec'), {'__name__': '__main__'})
    except SystemExit:
        pass
    except BaseException as e:
        tb = e.__traceback__.tb_next
        err = ''.join(traceback.format_exception(type(e), e, tb))
    finally:
        sys.stdout, sys.stderr = old
    return [out.getvalue()[:20000], err]
_jaris`;
const ready = (async () => {
  const { loadPyodide } = await import('https://cdn.jsdelivr.net/npm/pyodide@314.0.8/pyodide.mjs');
  const py = await loadPyodide();
  return { py, run: py.runPython(RUN) };
})();
ready.then(() => postMessage({ ready: true }), e => postMessage({ broken: String(e) }));
onmessage = async ({ data }) => {
  const { py, run } = await ready;
  try { await py.loadPackagesFromImports(data); } catch { /* l'import échouera avec un message clair */ }
  const r = run(data);
  postMessage({ out: r.get(0), err: r.get(1) });
  r.destroy();
};

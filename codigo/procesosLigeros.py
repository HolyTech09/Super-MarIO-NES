"""Entornos en paralelo para SB3 cuyos procesos hijos no importan SB3 ni torch.

SubprocVecEnv de SB3 manda a cada proceso su propia funcion _worker y su CloudpickleWrapper; al recibirlos el
hijo importa stable_baselines3 completo y con el torch y todas sus dll de cuda, unos 1.7 GB por proceso en windows.
Con 16 entornos y dos entrenamientos a la vez eso agota la memoria virtual. Aqui el trabajador y la envoltura
viven en este modulo, que solo importa lo minimo; el lado principal sigue usando la clase de SB3.
"""
import multiprocessing as mp

import cloudpickle


class EnvolturaCloudpickle:
    def __init__(self, funcion):
        self.funcion = funcion

    def __getstate__(self):
        return cloudpickle.dumps(self.funcion)

    def __setstate__(self, estado):
        self.funcion = cloudpickle.loads(estado)


def estaEnvuelto(env, claseEnvoltura):
    while env is not None:
        if isinstance(env, claseEnvoltura):
            return True
        env = getattr(env, 'env', None)
    return False


def trabajador(remoto, remotoPadre, envoltura):
    # mismo protocolo que stable_baselines3.common.vec_env.subproc_vec_env._worker (sb3 2.8.0)
    remotoPadre.close()
    env = envoltura.funcion()
    infoReset = {}
    while True:
        try:
            comando, datos = remoto.recv()
            if comando == 'step':
                observacion, recompensa, terminado, truncado, info = env.step(datos)
                hecho = terminado or truncado
                info['TimeLimit.truncated'] = truncado and not terminado
                if hecho:
                    info['terminal_observation'] = observacion
                    observacion, infoReset = env.reset()
                remoto.send((observacion, recompensa, hecho, info, infoReset))
            elif comando == 'reset':
                opciones = {'options': datos[1]} if datos[1] else {}
                observacion, infoReset = env.reset(seed=datos[0], **opciones)
                remoto.send((observacion, infoReset))
            elif comando == 'render':
                remoto.send(env.render())
            elif comando == 'close':
                env.close()
                remoto.close()
                break
            elif comando == 'get_spaces':
                remoto.send((env.observation_space, env.action_space))
            elif comando == 'env_method':
                metodo = env.get_wrapper_attr(datos[0])
                remoto.send(metodo(*datos[1], **datos[2]))
            elif comando == 'get_attr':
                remoto.send(env.get_wrapper_attr(datos))
            elif comando == 'has_attr':
                try:
                    env.get_wrapper_attr(datos)
                    remoto.send(True)
                except AttributeError:
                    remoto.send(False)
            elif comando == 'set_attr':
                remoto.send(setattr(env, datos[0], datos[1]))
            elif comando == 'is_wrapped':
                remoto.send(estaEnvuelto(env, datos))
            else:
                raise NotImplementedError(f'el trabajador no conoce el comando {comando}')
        except (EOFError, KeyboardInterrupt):
            break


def entornosEnParalelo(funciones):
    """SubprocVecEnv de SB3 con el trabajador de este modulo. Solo se llama desde el proceso principal."""
    import os
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    # los hijos heredan estas variables; con 32 hilos openblas y opencv reservan memoria por hilo en cada proceso
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
        os.environ.setdefault(variable, '1')

    class SubprocLigero(SubprocVecEnv):
        def __init__(self, funcionesEntorno):
            self.waiting = False
            self.closed = False
            contexto = mp.get_context('spawn')
            self.remotes, self.work_remotes = zip(*[contexto.Pipe() for _ in funcionesEntorno])
            self.processes = []
            for trabajo, remoto, funcion in zip(self.work_remotes, self.remotes, funcionesEntorno):
                proceso = contexto.Process(target=trabajador, args=(trabajo, remoto, EnvolturaCloudpickle(funcion)),
                                           daemon=True)
                proceso.start()
                self.processes.append(proceso)
                trabajo.close()
            self.remotes[0].send(('get_spaces', None))
            espacioObservacion, espacioAccion = self.remotes[0].recv()
            VecEnv.__init__(self, len(funcionesEntorno), espacioObservacion, espacioAccion)

        def env_is_wrapped(self, wrapper_class, indices=None):
            # preguntarle a los hijos obliga a mandarles la clase, y al recibirla importan sb3 y torch;
            # VecMonitor lo pregunta por Monitor y nuestros entornos nunca lo usan
            return [False] * len(self._get_indices(indices))

    return SubprocLigero(funciones)

import { FirebaseApp, getApp, getApps, initializeApp } from 'firebase/app';
import { getAuth, GoogleAuthProvider } from 'firebase/auth';
import {
  doc,
  Firestore,
  getDocFromServer,
  getFirestore,
  initializeFirestore,
  memoryLocalCache,
} from 'firebase/firestore';
import firebaseConfig from '../firebase-applet-config.json';

// Singleton Firebase App initialization (prevents duplicate-app errors on hot reload/module re-eval)
export const firebaseApp: FirebaseApp =
  getApps().length > 0 ? getApp() : initializeApp(firebaseConfig);

// Initialize Firestore targeting the provisioned database ID (`ai-studio-alokmllab-...`).
// Using experimentalForceLongPolling bypasses proxy/firewall/iframe WebChannel streaming stalls
// that cause the 10-second "Could not reach Cloud Firestore backend" offline timeout.
function createFirestoreClient(): Firestore {
  const databaseId = firebaseConfig.firestoreDatabaseId;
  try {
    return initializeFirestore(
      firebaseApp,
      {
        experimentalForceLongPolling: true,
        experimentalLongPollingOptions: { timeoutSeconds: 15 },
        localCache: memoryLocalCache(),
      },
      databaseId,
    );
  } catch {
    return getFirestore(firebaseApp, databaseId);
  }
}

export const db: Firestore = createFirestoreClient();
export const auth = getAuth(firebaseApp);
export const googleProvider = new GoogleAuthProvider();

export type FirestoreConnectionState = 'connecting' | 'connected' | 'offline' | 'error';

export interface FirestoreConnectionSnapshot {
  state: FirestoreConnectionState;
  lastCheckedAt: string | null;
  lastSuccessAt: string | null;
  errorMessage: string | null;
  projectId: string;
  databaseId: string;
}

const connectionSnapshot: FirestoreConnectionSnapshot = {
  state: 'connecting',
  lastCheckedAt: null,
  lastSuccessAt: null,
  errorMessage: null,
  projectId: firebaseConfig.projectId,
  databaseId: firebaseConfig.firestoreDatabaseId,
};

const listeners = new Set<(snap: FirestoreConnectionSnapshot) => void>();

function notifyConnectionListeners() {
  const copy = { ...connectionSnapshot };
  listeners.forEach((fn) => fn(copy));
}

export function getFirestoreConnectionSnapshot(): FirestoreConnectionSnapshot {
  return { ...connectionSnapshot };
}

export function subscribeFirestoreConnection(
  listener: (snap: FirestoreConnectionSnapshot) => void,
): () => void {
  listeners.add(listener);
  listener({ ...connectionSnapshot });
  return () => {
    listeners.delete(listener);
  };
}

export function reportFirestoreConnected(): void {
  const now = new Date().toISOString();
  connectionSnapshot.state = 'connected';
  connectionSnapshot.lastCheckedAt = now;
  connectionSnapshot.lastSuccessAt = now;
  connectionSnapshot.errorMessage = null;
  notifyConnectionListeners();
}

export function reportFirestoreError(err: unknown): void {
  const now = new Date().toISOString();
  const message = err instanceof Error ? err.message : String(err);
  const transient = isTransientFirestoreError(err);
  connectionSnapshot.state = transient ? 'offline' : 'error';
  connectionSnapshot.lastCheckedAt = now;
  connectionSnapshot.errorMessage = message;
  notifyConnectionListeners();
}

export function isTransientFirestoreError(err: unknown): boolean {
  const code =
    typeof err === 'object' && err !== null && 'code' in err
      ? String((err as { code?: unknown }).code || '').toLowerCase()
      : '';
  const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();

  return (
    code === 'unavailable' ||
    code === 'deadline-exceeded' ||
    code === 'aborted' ||
    code === 'resource-exhausted' ||
    msg.includes('client is offline') ||
    msg.includes('could not reach cloud firestore backend') ||
    msg.includes("backend didn't respond") ||
    msg.includes('network') ||
    msg.includes('unavailable') ||
    msg.includes('timeout')
  );
}

export async function withFirestoreRetry<T>(
  operation: () => Promise<T>,
  maxAttempts = 3,
): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const result = await operation();
      reportFirestoreConnected();
      return result;
    } catch (err) {
      lastError = err;
      if (!isTransientFirestoreError(err) || attempt >= maxAttempts) {
        if (isTransientFirestoreError(err)) {
          reportFirestoreError(err);
        }
        throw err;
      }
      const delayMs = 450 * Math.pow(2, attempt - 1);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  throw lastError;
}

export enum OperationType {
  CREATE = 'create',
  UPDATE = 'update',
  DELETE = 'delete',
  LIST = 'list',
  GET = 'get',
  WRITE = 'write',
}

export interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: {
      providerId?: string | null;
      email?: string | null;
    }[];
  };
}

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null,
): never {
  if (isTransientFirestoreError(error)) {
    reportFirestoreError(error);
  }
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: auth.currentUser?.uid,
      email: auth.currentUser?.email,
      emailVerified: auth.currentUser?.emailVerified,
      isAnonymous: auth.currentUser?.isAnonymous,
      tenantId: auth.currentUser?.tenantId,
      providerInfo:
        auth.currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) || [],
    },
    operationType,
    path,
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

let inFlightProbe: Promise<FirestoreConnectionSnapshot> | null = null;

/**
 * Verifies real server reachability against Firestore using getDocFromServer
 * on an allowed public-get document path, with automatic backoff retry on transient errors.
 * Never claims 'connected' if the backend cannot be reached.
 */
export async function testFirestoreConnection(
  maxAttempts = 3,
): Promise<FirestoreConnectionSnapshot> {
  if (inFlightProbe) return inFlightProbe;

  connectionSnapshot.state = 'connecting';
  connectionSnapshot.errorMessage = null;
  notifyConnectionListeners();

  inFlightProbe = (async () => {
    try {
      await withFirestoreRetry(
        () => getDocFromServer(doc(db, 'certificates', 'ALS-CONN-PROBE')),
        maxAttempts,
      );
      return getFirestoreConnectionSnapshot();
    } catch (error) {
      reportFirestoreError(error);
      if (isTransientFirestoreError(error)) {
        console.error(
          'Firestore backend is currently unreachable. Operating in offline fallback until reconnected.',
          error,
        );
      }
      return getFirestoreConnectionSnapshot();
    } finally {
      inFlightProbe = null;
    }
  })();

  return inFlightProbe;
}

if (typeof window !== 'undefined') {
  void testFirestoreConnection(3);
  window.addEventListener('online', () => {
    void testFirestoreConnection(3);
  });
  window.addEventListener('offline', () => {
    reportFirestoreError(new Error('Browser reported network offline.'));
  });
}

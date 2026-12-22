import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  RUN_LOCK_OWNER_BATCH_A2V,
  RUN_LOCK_OWNER_BATCH_I2V_LONG,
  __resetRunLockForTests,
  acquireRunLock,
  getRunLockOwner,
  isRunLockHeld,
  releaseRunLock,
  subscribeRunLock,
} from "./runLock";

describe("runLock", () => {
  beforeEach(() => {
    __resetRunLockForTests();
  });

  it("保持中の二重取得はnull（再入不可）——所有者ラベルが同じでも取れない", () => {
    const first = acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V);
    expect(first).not.toBeNull();

    expect(acquireRunLock(RUN_LOCK_OWNER_BATCH_I2V_LONG)).toBeNull();
    expect(acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V)).toBeNull();
    // 保持者は最初の取得者のまま。
    expect(getRunLockOwner()).toBe("batch-a2v");
  });

  // 本方式の存在理由そのもの: 常時マウントの反対側が「自分はidleだから解放」と
  // 誤って走行中のロックを解放する事故を、トークン不一致で必ず弾く。
  it("誤ったトークンでの解放は拒否され、ロックは保持されたまま", () => {
    const held = acquireRunLock(RUN_LOCK_OWNER_BATCH_I2V_LONG);
    const forged = { owner: "batch-i2v-long", serial: held?.serial ?? 1 };

    expect(releaseRunLock(forged)).toBe(false);
    expect(releaseRunLock(null)).toBe(false);
    expect(releaseRunLock(undefined)).toBe(false);
    expect(isRunLockHeld()).toBe(true);
    expect(getRunLockOwner()).toBe("batch-i2v-long");

    // 本物のトークンなら通る。
    expect(releaseRunLock(held)).toBe(true);
  });

  it("解放済みトークンでの二度目の解放は、その後の他所有者のロックを奪わない", () => {
    const stale = acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V);
    expect(releaseRunLock(stale)).toBe(true);

    const fresh = acquireRunLock(RUN_LOCK_OWNER_BATCH_I2V_LONG);
    expect(releaseRunLock(stale)).toBe(false);
    expect(getRunLockOwner()).toBe("batch-i2v-long");

    expect(releaseRunLock(fresh)).toBe(true);
  });

  it("取得・解放それぞれで購読者へ通知し、購読解除後は通知しない", () => {
    const listener = vi.fn();
    const unsubscribe = subscribeRunLock(listener);

    const token = acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V);
    expect(listener).toHaveBeenCalledTimes(1);

    // 取得失敗（保持中）は状態が変わらないので通知しない。
    acquireRunLock(RUN_LOCK_OWNER_BATCH_I2V_LONG);
    expect(listener).toHaveBeenCalledTimes(1);

    // 誤トークンの解放も状態が変わらないので通知しない。
    releaseRunLock({ owner: "batch-a2v", serial: 999 });
    expect(listener).toHaveBeenCalledTimes(1);

    releaseRunLock(token);
    expect(listener).toHaveBeenCalledTimes(2);

    unsubscribe();
    acquireRunLock(RUN_LOCK_OWNER_BATCH_A2V);
    expect(listener).toHaveBeenCalledTimes(2);
  });
});

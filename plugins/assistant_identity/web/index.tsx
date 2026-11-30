import type { WebHostContextV1 } from "@akashic/web-ui-v1";
import { Check, Field, registerForm } from "@akashic/plugin-kit/configuration";

export function activate(ctx: WebHostContextV1) {
  return registerForm(ctx, {
    id: "assistant_identity",
    title: "助手名称",
    description: "自定义界面与对话中展示的助手名称；不影响底层会话与技术协议。",
    family: "agent",
    familyLabel: "对话与智能体",
    switchable: false,
    fields: ({ values, change, status }) => <>
      <Field
        label="显示名称"
        name="name"
        type="text"
        value={values.name}
        fallback={status.defaults?.name}
        change={change}
        hint="显示在左上角导航、对话标题、引用条、引导与系统提示词中；清空并保存可恢复默认 Akashic"
      />
      <Check
        label="在登录页也显示该名称"
        name="expose_on_login"
        value={values.expose_on_login}
        fallback={status.defaults?.expose_on_login}
        change={change}
        hint="未登录时即可见到登录页，默认保留系统名 Akashic 以保护私人称呼"
      />
    </>,
  });
}

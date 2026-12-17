import Markdown from 'react-markdown';

interface MarkdownTextProps {
  content: string;
  className?: string;
}

export function MarkdownText({ content, className = '' }: MarkdownTextProps) {
  return (
    <div className={`jarvis-markdown space-y-2 break-words ${className}`}>
      <Markdown
        components={{
          a: ({ href, children }) => (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="underline text-white hover:text-[#42d1f5] transition-colors"
            >
              {children}
            </a>
          ),
          ul: ({ children }) => (
            <ul className="list-disc pl-5 space-y-1">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="list-decimal pl-5 space-y-1">{children}</ol>
          ),
          code: ({ children, className: codeClass }) => {
            const isBlock = Boolean(codeClass);
            return isBlock ? (
              <code className="block bg-black/70 border border-[#42d1f5]/25 rounded p-2.5 text-xs overflow-x-auto text-white/90">
                {children}
              </code>
            ) : (
              <code className="bg-black/60 border border-[#42d1f5]/20 rounded px-1 py-0.5 text-xs text-white">
                {children}
              </code>
            );
          },
          strong: ({ children }) => (
            <strong className="font-bold text-white">{children}</strong>
          ),
        }}
      >
        {content}
      </Markdown>
    </div>
  );
}

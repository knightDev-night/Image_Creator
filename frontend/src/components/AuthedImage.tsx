import { useEffect, useState, type ImgHTMLAttributes } from "react";
import { authedObjectUrl } from "../api/client";

/** <img> that loads through the API with the Authorization header. */
export function AuthedImage({ fileUrl, alt, ...rest }: { fileUrl: string; alt: string } & ImgHTMLAttributes<HTMLImageElement>) {
  const [src, setSrc] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let alive = true;
    authedObjectUrl(fileUrl)
      .then((u) => alive && setSrc(u))
      .catch(() => alive && setFailed(true));
    return () => {
      alive = false;
    };
  }, [fileUrl]);
  if (failed) return <div className="img-fallback" role="img" aria-label={`${alt} (failed to load)`}>Unavailable</div>;
  if (!src) return <div className="img-skeleton" role="img" aria-label={`${alt} (loading)`} />;
  return <img src={src} alt={alt} {...rest} />;
}
